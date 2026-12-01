"""报告数表补齐（P0/P1）：HAC 明细、IC 自相关、月度非重叠、funding 频率分布、可加对数归因、
中性化分层、bootstrap 块长。

为什么单独一个模块：复核意见认为「报告主张已做验证，但关键数字藏在未交付的 artifact
路径里」属于审计问题，不是排版问题。这里把正文需要的表统一生成到
artifacts/report_tables/，正文只从这些文件抄数，避免手工复制导致数字漂移。

输出：artifacts/report_tables/
  nw_detail.csv          IC 均值 / naive SE / NW(5,10,21,63) SE 与 t / ACF(1,5,21)
  ic_monthly.csv         21D 前瞻、每 21 日取样（非重叠）的 IC 与 t
  funding_freq.csv       结算频率分布（8h / 4h / 1h）：记录数、合约数、生效区间
  log_attribution.csv    日度对数收益逐日累加的可加归因（gross / cost / funding / total）
  beta_attr_summary.csv  beta 归因（对数可加，与 log_attribution 的 gross_log 逐位闭合）
  neutralize.csv         2/4/5 控分层残差 IC 与 t，符号统一为「越大越好」口径
  bootstrap_block.csv    块长 10/21/42 的 95% 区间与重采样中为负的比例
  factor_blocks.csv      日度 IC |r| > 0.7 的连通分量（信息块）与块均 IC

依赖：neutralize / bootstrap 两项读的是 rigor 与 inference 的产物，
因此本模块在 audit 链里排在 rigor / rigor2 之后。

运行：.venv/bin/python scripts/run_stage.py audit
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from crypto_mf import config as cfg
from crypto_mf.paths import ARTIFACTS, ROOT
from crypto_mf.data import loader as dl
from crypto_mf.factors import engine as fe
from crypto_mf.factors import research as fr

OUT = ARTIFACTS / "report_tables"
OUT.mkdir(parents=True, exist_ok=True)

CORE = ["parkinson_30d", "vol_30d", "tail_count_30d", "amihud_60d",
        "downside_vol_30d", "ret_1d", "age_days", "funding_sum_7d"]

LAGS = (5, 10, 21, 63)


def log(m: str = "") -> None:
    print(m, flush=True)


def nw_se(x: np.ndarray, max_lag: int) -> float:
    """与 factors.research.newey_west_t 同一估计量，这里显式返回标准误。"""
    n = len(x)
    if n < 3:
        return float("nan")
    d = x - x.mean()
    var = float((d ** 2).sum())
    for lag in range(1, max_lag + 1):
        w = 1.0 - lag / (max_lag + 1.0)
        var += 2.0 * w * float((d[lag:] * d[:-lag]).sum())
    var /= n
    return math.sqrt(var / n) if var > 0 else float("nan")


def acf(x: np.ndarray, lag: int) -> float:
    if len(x) <= lag:
        return float("nan")
    d = x - x.mean()
    den = float((d ** 2).sum())
    return float((d[lag:] * d[:-lag]).sum() / den) if den > 0 else float("nan")


# ------------------------------------------------------------------ 1. HAC 明细
def nw_detail() -> pd.DataFrame:
    ic = pd.read_csv(ARTIFACTS / "stage1_factor/factor_ic_timeseries.csv",
                     index_col=0, parse_dates=True)
    rows = []
    for f in CORE:
        if f not in ic.columns:
            continue
        s = ic[f].dropna()
        x = s.values
        n = len(x)
        naive_se = float(s.std(ddof=1) / np.sqrt(n))
        row = {"factor": f, "n": n, "ic_mean": float(x.mean()),
               "naive_se": naive_se, "t_naive": float(x.mean() / naive_se),
               "acf1": acf(x, 1), "acf5": acf(x, 5), "acf21": acf(x, 21)}
        for lag in LAGS:
            se = nw_se(x, lag)
            row[f"se_lag{lag}"] = se
            row[f"t_lag{lag}"] = float(x.mean() / se) if se and se > 0 else float("nan")
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "nw_detail.csv", index=False, encoding="utf-8-sig")
    log("[1] nw_detail.csv")
    log(df.round(4).to_string(index=False))
    return df


# ------------------------------------------------------------------ 2. 月度非重叠 IC
def ic_monthly() -> pd.DataFrame:
    """21D 前瞻收益、每 21 个交易日取样一次（真正非重叠），重算 IC 与 t。"""
    pool, close = fr.build_pool()
    uni_map = dl.universe_by_month()
    dates = dl.trading_dates()
    fwd1 = fr.forward_returns(close, horizons=(1,))[1]
    fwd21 = fr.forward_returns(close, horizons=(21,))[21]
    # 与 3.4 的 IC 序列同一套对齐分数（基础因子用先验方向，扩展因子用全样本符号）
    scores, _signs, _ic_raw = fr.build_scores(pool, fwd1, uni_map, dates)

    rows = []
    for f in CORE:
        if f not in scores:
            continue
        sc = scores[f]
        sub = [d for d in dates if dates.get_loc(d) % 21 == 0]
        ic_non = fr.daily_ic(sc, fwd21, uni_map, sub).dropna()
        n = len(ic_non)
        if n < 4:
            continue
        se = float(ic_non.std(ddof=1) / np.sqrt(n))
        rows.append({"factor": f, "n_month": n, "ic_mean": float(ic_non.mean()),
                     "se": se, "t": float(ic_non.mean() / se),
                     "nw_t_lag1": fr.newey_west_t(ic_non, max_lag=1),
                     "win_rate": float((ic_non > 0).mean())})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "ic_monthly.csv", index=False, encoding="utf-8-sig")
    log("[2] ic_monthly.csv")
    log(df.round(4).to_string(index=False))
    return df


# ------------------------------------------------------------------ 3. funding 频率分布
def funding_freq() -> pd.DataFrame:
    raw = pd.read_csv(ROOT / "data/interim/funding_raw.csv",
                      usecols=["calc_time", "funding_interval_hours", "symbol"])
    raw["ts"] = pd.to_datetime(raw["calc_time"], unit="ms")
    raw["date"] = raw["ts"].dt.normalize()
    g = raw.groupby("funding_interval_hours")
    rows = []
    for h, d in g:
        rows.append({
            "interval_hours": int(h),
            "n_records": len(d),
            "n_symbols": d["symbol"].nunique(),
            "first_date": d["date"].min().date().isoformat(),
            "last_date": d["date"].max().date().isoformat(),
            "settles_per_day": round(24 / h, 2),
            "share_records": len(d) / len(raw),
        })
    df = pd.DataFrame(rows).sort_values("interval_hours")
    df.to_csv(OUT / "funding_freq.csv", index=False, encoding="utf-8-sig")
    log("[3] funding_freq.csv")
    log(df.to_string(index=False))

    # 逐合约：是否出现频率切换
    per = raw.groupby("symbol")["funding_interval_hours"].agg(["nunique", "max"])
    switch = int((per["nunique"] > 1).sum())
    log(f"    频率发生过切换的合约数：{switch} / {len(per)}")
    df.attrs["switch"] = switch
    df.attrs["n_contracts"] = len(per)
    return df


# ------------------------------------------------------------------ 4. 可加对数归因
def log_attribution() -> pd.DataFrame:
    nav = pd.read_csv(ARTIFACTS / "stage2_portfolio/final/nav.csv",
                      index_col=0, parse_dates=True)
    g = nav["gross_ret"].astype(float)
    net = nav["net_ret"].astype(float)
    cost = nav["cost"].astype(float)          # nav.csv 里 cost 记正数（成本幅度）
    fund = nav["funding_pnl"].astype(float)

    chk = float((net - (g - cost + fund)).abs().max())
    lg = np.log1p(g)
    lgc = np.log1p(g - cost)
    lnet = np.log1p(net)

    comp = pd.DataFrame({
        "gross_log": lg,
        "cost_log": lgc - lg,
        "funding_log": lnet - lgc,
        "total_log": lnet,
    })
    comp.to_csv(OUT / "log_attribution_daily.csv", encoding="utf-8-sig")

    def row(name, s: pd.Series) -> dict:
        c = comp.loc[s.index]
        tot = float(c["total_log"].sum())
        return {"segment": name, "days": len(c),
                "gross_log": float(c["gross_log"].sum()),
                "cost_log": float(c["cost_log"].sum()),
                "funding_log": float(c["funding_log"].sum()),
                "total_log": tot,
                "log_check": float(c[["gross_log", "cost_log", "funding_log"]].sum(axis=1).sum()
                                    - tot),
                "simple_total": float(np.expm1(tot))}

    rows = [row("全样本", nav["gross_ret"])]
    # 后段诊断期：以 2024 年最后一个交易日为基期（与报告 −44.34% 同口径，
    # 即 2025 年第一个交易日的收益仍计入诊断期）
    base = nav.index[nav.index < cfg.OOS_START][-1]
    diag = nav.loc[nav.index > base]
    if len(diag):
        rows.append(row("后段诊断期", diag["gross_ret"]))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "log_attribution.csv", index=False, encoding="utf-8-sig")
    log("[4] log_attribution.csv  (net = gross − cost + funding 最大偏差 %.2e)" % chk)
    log(df.round(4).to_string(index=False))
    return df


# ------------------------------------------------------------------ 4b. beta 归因（对数可加）
def beta_attribution() -> pd.DataFrame:
    """beta 归因，必须与 4.5 用同一序列、同一聚合算子（对数），否则无法对账。

    旧 6.5 表头写「组合累计（对数）+3.17」，实际是 Σ(β_t·r_t) 与 Σr_t 的
    **简单收益逐日和**（arithmetic），既不加复利也不对数，与 4.5 的
    Σlog(1+g) = 1.5321 是两种算子，不可能同时成立。这里改为：

        log(1+g_t) = log(1+β_t·r_BTC,t) + 残差_t

    逐日闭合、逐段加总闭合，且 Σlog(1+g) 与 log_attribution 的 gross_log 逐位相等。
    首 59 日 β 用 60D 窗口的首个估计回填（bfill），使 2,236 日全覆盖——否则
    beta_attr.csv 会少 59 天，与 4.5 差 0.0117 对数点而无法解释。
    """
    nav = pd.read_csv(ARTIFACTS / "stage2_portfolio/final" / "nav.csv",
                      index_col=0, parse_dates=True)
    g = nav["gross_ret"].astype(float)
    r = nav["nav_btc"].pct_change().fillna(0.0)
    beta = (g.rolling(60).cov(r) / r.rolling(60).var()).bfill()
    b = beta * r
    lg, lb = np.log1p(g), np.log1p(b)

    base = g.index[g.index < pd.Timestamp(cfg.OOS_START)][-1]
    segs = [("全样本", g.index), ("后段诊断期", g.index[g.index > base])]

    ref = pd.read_csv(OUT / "log_attribution.csv").set_index("segment")["gross_log"]
    rows = []
    for name, idx in segs:
        L, B = float(lg.loc[idx].sum()), float(lb.loc[idx].sum())
        A, AB = float(g.loc[idx].sum()), float(b.loc[idx].sum())
        rows.append({"segment": name, "days": len(idx),
                     "port_log": L, "beta_log": B, "resid_log": L - B,
                     "beta_share": B / L, "mean_beta": float(beta.loc[idx].mean()),
                     "port_simple_sum": A, "beta_simple_sum": AB,
                     "beta_share_simple": AB / A,
                     "gap_vs_45": L - float(ref[name])})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "beta_attr_summary.csv", index=False, encoding="utf-8-sig")
    gap = float(df["gap_vs_45"].abs().max())
    if gap > 1e-9:
        raise AssertionError(f"beta 归因与 4.5 的 gross_log 不闭合：{gap:.3e}")
    log("[4b] beta_attr_summary.csv  (log 口径，与 4.5 gross_log 最大偏差 %.2e)" % gap)
    log(df.round(4).to_string(index=False))
    return df


# ------------------------------------------------------------------ 5. 中性化分层
# rigor2.neutralize_layers 对所有因子统一做 s = z × (−1)，所以 age_days / down_up_30d
# 这两行在原始 CSV 里是负号。报告 3.6 用「越大越好」口径（正 = 值越大、未来收益越高），
# 需要把这两行整体反号，否则读者会以为「老币不利」。
SIGN_FLIP = {"age_days", "down_up_30d"}


def neutralize_table() -> pd.DataFrame:
    src = ARTIFACTS / "rigor/neutralize_layers.csv"
    df = pd.read_csv(src)
    for c in ("ic_raw", "ctrl2_size_age", "ctrl3_size_beta_mom",
              "ctrl4_size_age_beta_mom", "ctrl5_plus_vol"):
        df[c] = df[c].where(~df["factor"].isin(SIGN_FLIP), -df[c])
    for c in ("ctrl2_size_age_t", "ctrl3_size_beta_mom_t",
              "ctrl4_size_age_beta_mom_t", "ctrl5_plus_vol_t"):
        df[c] = df[c].where(~df["factor"].isin(SIGN_FLIP), -df[c])
    df = df.rename(columns={
        "ic_raw": "ic",
        "ctrl2_size_age": "ctrl_size_age",
        "ctrl2_size_age_t": "t_ctrl_size_age",
        "ctrl3_size_beta_mom": "ctrl_size_beta_mom",
        "ctrl3_size_beta_mom_t": "t_ctrl_size_beta_mom",
        "ctrl4_size_age_beta_mom": "ctrl_size_age_beta_mom",
        "ctrl4_size_age_beta_mom_t": "t_ctrl_size_age_beta_mom",
        "ctrl5_plus_vol": "ctrl_plus_vol30",
        "ctrl5_plus_vol_t": "t_ctrl_plus_vol30",
    })
    df["keep_ratio_4ctrl"] = df["ctrl_size_age_beta_mom"] / df["ic"]
    df.to_csv(OUT / "neutralize.csv", index=False, encoding="utf-8-sig")
    log("[5] neutralize.csv（符号已统一为「越大越好」，age_days / down_up_30d 反号）")
    log(df.round(4).to_string(index=False))
    return df


# ------------------------------------------------------------------ 6. bootstrap 块长
def bootstrap_table() -> pd.DataFrame:
    src = ARTIFACTS / "dd_audit/bootstrap_block.csv"
    df = pd.read_csv(src, encoding="utf-8-sig")
    out = df[["factor", "n", "ic_mean"]].copy()
    for b in (10, 21, 42):
        out[f"lo_b{b}"] = df[f"lo_b{b}"]
        out[f"hi_b{b}"] = df[f"hi_b{b}"]
        out[f"neg_b{b}"] = df[f"neg_share_b{b}"]
    out["crosses_zero"] = (
        (out[["lo_b10", "lo_b21", "lo_b42"]].min(axis=1) < 0)
        & (out[["hi_b10", "hi_b21", "hi_b42"]].max(axis=1) > 0)
    )
    out.to_csv(OUT / "bootstrap_block.csv", index=False, encoding="utf-8-sig")
    log("[6] bootstrap_block.csv（stationary bootstrap，块长 10/21/42，400 次）")
    log(out.round(4).to_string(index=False))
    return out


# ------------------------------------------------------------------ 7. 因子信息块
def factor_blocks(threshold: float = 0.7) -> pd.DataFrame:
    """按日度 IC 序列 |r| > threshold 取连通分量，把 37 个因子塌缩成信息块。

    为什么需要这张表：正文 3.2 用「14 个块」解释「28 个显著不等于 28 个 alpha」，
    但这条结构此前只写在文字里，没有产物可核。块内平均 IC 会被重复计数，
    因此先按相关性合并，再看每块的代表性强度。
    """
    ic = pd.read_csv(ARTIFACTS / "stage1_factor/factor_ic_timeseries.csv",
                     index_col=0, parse_dates=True)
    corr = ic.corr()
    names = list(corr.columns)
    parent = {n: n for n in names}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if abs(corr.at[a, b]) > threshold:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[rb] = ra

    groups: dict = {}
    for n in names:
        groups.setdefault(find(n), []).append(n)

    fs = pd.read_csv(ARTIFACTS / "stage1_factor/factor_summary.csv").set_index("factor")["ic_mean"]
    rows = []
    for members in sorted(groups.values(), key=lambda g: (-len(g), sorted(g)[0])):
        rows.append({
            "block_id": len(rows) + 1,
            "size": len(members),
            "mean_ic": float(fs[members].mean()),
            "factors": ";".join(members),
        })
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "factor_blocks.csv", index=False, encoding="utf-8-sig")
    log(f"[7] factor_blocks.csv（|r|>{threshold} 连通分量：{len(out)} 块，"
        f"最大 {int(out['size'].max())} 个，块均 IC {float(out['mean_ic'].iloc[0]):.4f}）")
    return out


def main() -> None:
    log("=" * 90)
    log("报告数表补齐：HAC 明细 / 月度非重叠 / funding 频率 / 对数归因 / 中性化 / bootstrap / 信息块")
    log("=" * 90)
    nw_detail()
    ic_monthly()
    funding_freq()
    log_attribution()
    beta_attribution()
    neutralize_table()
    bootstrap_table()
    factor_blocks()
    log("\n完成：" + str(OUT))


if __name__ == "__main__":
    main()
