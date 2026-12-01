"""严格化补强实验（对应评审 P0/P1/P2 九项问题）。

输出目录：artifacts/rigor/
  walkforward_grid.csv   参数网格全样本回测（λ × freq × buffer）
  walkforward_oos.csv    walk-forward 严格样本外拼接
  neutralize5.csv        五控中性化（size / age / beta / vol / momentum）
  ic_bootstrap.csv       block bootstrap 的 IC 置信区间
  capacity.csv           PIT 可交易容量（ADV 约束下的 AUM 上限）
  holding_bridge.csv     IC 持有期与组合持有期的桥梁
  beta_attr.csv          滚动 beta 归因（β·r_BTC + α，日度；简单收益口径，仅作过程产物）
  trials.csv             试验次数与 Deflated Sharpe

运行：.venv/bin/python scripts/run_stage.py audit
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd

from crypto_mf.data import loader as dl
from crypto_mf.factors import research as fr
from crypto_mf.factors import engine as fe
from crypto_mf.experiments.stage2_portfolio import baseline as s3
from crypto_mf.experiments.stage2_portfolio import funding_lambda as fl
from crypto_mf.experiments.stage2_portfolio import rebalance_buffer as rb
from crypto_mf.portfolio import backtest as bt
from crypto_mf.paths import ARTIFACTS, ROOT
from crypto_mf.portfolio import construction as port

OUT = ARTIFACTS / "rigor"
OUT.mkdir(parents=True, exist_ok=True)

LAMBDAS = [0.0, 1.0, 2.0, 3.0]
FREQS = [1, 3, 7]
BUFFERS = [1.0, 1.5, 2.0, 2.5]


# ---------------------------------------------------------------- P0-1 walk-forward
def walkforward(alpha, fund_z, uni_map, dates):
    """全网格跑一遍，再按 6 个月滚动拼严格样本外净值。"""
    rows, nets = [], {}
    for lam, fq, bm in itertools.product(LAMBDAS, FREQS, BUFFERS):
        tg = rb.generate_targets(alpha, fund_z, uni_map, dates, lam, fq, bm)
        res = bt.run_backtest(port.build_positions(tg), dates)
        s = bt.summarize(res)
        rows.append({"lam": lam, "freq": fq, "buffer": bm, "nav_end": float(res["nav"].iloc[-1]),
                     "sharpe": s["sharpe"], "max_dd": s["max_dd"],
                     "turnover_oneside": s["avg_turnover_oneside"], "total_cost": s["total_cost"]})
        nets[(lam, fq, bm)] = res["net_ret"]
    grid = pd.DataFrame(rows).sort_values("sharpe", ascending=False)
    grid.to_csv(OUT / "walkforward_grid.csv", index=False)
    print(f"  [1/7] grid {len(grid)} 组，最优 Sharpe {grid.iloc[0]['sharpe']:.3f}")

    net_df = pd.DataFrame({f"lam{k[0]}_f{k[1]}_b{k[2]}": v for k, v in nets.items()})
    net_df.index = pd.DatetimeIndex(dates)
    # 落盘候选收益矩阵：overfit 的 RC / SPA / PBO 直接复用，不必重跑 48 组
    net_df.index.name = "date"
    net_df.to_csv(OUT / "walkforward_nets.csv")

    # walk-forward：每 6 个月用「训练窗」Sharpe 选参，应用到下一段
    months = pd.Series(net_df.index.to_period("M")).drop_duplicates().sort_values().tolist()
    seg_recs, chosen, oos_parts = [], [], []
    start_i, seg_len = 24, 6  # 训练窗至少 24 个月
    for i in range(start_i, len(months), seg_len):
        train_end = months[i - 1]
        test_months = months[i:i + seg_len]
        if not test_months:
            break
        train_mask = net_df.index.to_period("M") <= train_end
        tr = net_df[train_mask]
        if len(tr) < 250:
            continue
        shp = tr.mean() / tr.std() * np.sqrt(365)
        best = shp.idxmax()
        test_mask = net_df.index.to_period("M").isin(test_months)
        seg = net_df.loc[test_mask, best]
        oos_parts.append(seg)
        seg_recs.append({
            "train_end": str(train_end), "test_from": str(test_months[0]), "test_to": str(test_months[-1]),
            "picked": best, "train_sharpe": float(shp[best]),
            "test_ret": float((1 + seg).prod() - 1),
            "test_sharpe": float(seg.mean() / seg.std() * np.sqrt(365)) if seg.std() > 0 else np.nan,
        })
        chosen.append(best)

    oos_net = pd.concat(oos_parts) if oos_parts else pd.Series(dtype=float)
    oos_nav = (1 + oos_net).cumprod()
    rec = pd.DataFrame(seg_recs)
    rec.to_csv(OUT / "walkforward_oos.csv", index=False)
    _r = oos_net.iloc[1:]
    summary = pd.DataFrame([{
        "oos_from": str(oos_net.index[0].date()) if len(oos_net) else "",
        "oos_to": str(oos_net.index[-1].date()) if len(oos_net) else "",
        "n_segments": len(rec),
        "oos_nav": float(oos_nav.iloc[-1]) if len(oos_nav) else np.nan,
        "oos_sharpe": float(oos_net.mean() / oos_net.std() * np.sqrt(365)) if len(oos_net) else np.nan,
        "oos_sharpe_drop_first": float(_r.mean() / _r.std() * np.sqrt(365)) if len(_r) else np.nan,
        "oos_max_dd": float((oos_nav / oos_nav.cummax() - 1).min()) if len(oos_nav) else np.nan,
        "distinct_picks": len(set(chosen)),
    }])
    summary.to_csv(OUT / "walkforward_summary.csv", index=False)
    oos_nav.rename("nav").to_frame().to_csv(OUT / "walkforward_oos_nav.csv")
    print(f"  [1/7] OOS {summary.iloc[0]['oos_from']}~{summary.iloc[0]['oos_to']} "
          f"净值 {summary.iloc[0]['oos_nav']:.3f} Sharpe {summary.iloc[0]['oos_sharpe']:.3f} "
          f"选参种类 {summary.iloc[0]['distinct_picks']}")
    return grid, summary


# ---------------------------------------------------------------- P1-6 五控中性化
def neutralize5(pool, fwd1, uni_map, dates, close):
    ret1 = close.pct_change(fill_method=None)
    btc = ret1["BTCUSDT"]
    m_ret, m_btc = ret1.rolling(60).mean(), btc.rolling(60).mean()
    cov = ret1.sub(m_ret).mul(btc.sub(m_btc), axis=0).rolling(60).mean()
    beta = cov.div((btc.sub(m_btc) ** 2).rolling(60).mean(), axis=0)

    controls = {
        "log_qv": np.log1p(pool["quote_volume_30d"].clip(lower=0)),
        "age_days": pool["age_days"],
        "beta60": beta,
        "vol_30d": pool["vol_30d"],
        "ret_30d": pool["ret_30d"],
    }
    rows = []
    for name in ["parkinson_30d", "vol_30d", "downside_vol_30d", "tail_count_30d",
                 "amihud_60d", "age_days", "down_up_30d", "ret_1d"]:
        s = fr.xs_zscore(pool[name])
        sign = -1.0 if name not in ("quote_volume_7d",) else 1.0
        s = s * sign
        ic = fr.daily_ic(s, fwd1, uni_map, dates)
        r2 = fr.xs_neutralize(s, {"log_qv": controls["log_qv"]}, uni_map, dates)
        r5 = fr.xs_neutralize(s, controls, uni_map, dates)
        ic2 = fr.daily_ic(r2, fwd1, uni_map, dates)
        ic5 = fr.daily_ic(r5, fwd1, uni_map, dates)
        rows.append({"factor": name, "ic_raw": float(ic.mean()), "ic_ctrl2": float(ic2.mean()),
                     "ic_ctrl5": float(ic5.mean()),
                     "share_left": float(ic5.mean() / ic.mean()) if ic.mean() else np.nan,
                     "nw_t_raw": fr.newey_west_t(ic), "nw_t_ctrl5": fr.newey_west_t(ic5)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "neutralize5.csv", index=False)
    print(f"  [2/7] 五控中性化完成，lowvol 残差占比 {df.iloc[0]['share_left']:.2f}")


# ---------------------------------------------------------------- P1-5 block bootstrap
def bootstrap_ic(pool, fwd1, uni_map, dates, n_boot=400, block=21):
    rng = np.random.default_rng(42)
    names = ["parkinson_30d", "vol_30d", "downside_vol_30d", "tail_count_30d", "amihud_60d",
             "age_days", "ret_1d", "down_up_30d", "funding_sum_7d", "funding_z_30d"]
    rows = []
    for name in names:
        s = fr.xs_zscore(pool[name]) * (-1.0 if name != "quote_volume_7d" else 1.0)
        ic = fr.daily_ic(s, fwd1, uni_map, dates)
        x = ic.dropna().to_numpy()
        n = len(x)
        if n < block * 3:
            continue
        n_blk = int(np.ceil(n / block))
        means = np.empty(n_boot)
        for b in range(n_boot):
            starts = rng.integers(0, n - block + 1, n_blk)
            samp = np.concatenate([x[s:s + block] for s in starts])[:n]
            means[b] = samp.mean()
        lo, hi = np.percentile(means, [2.5, 97.5])
        rows.append({"factor": name, "ic_mean": float(x.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
                     "boot_se": float(means.std(ddof=1)), "share_neg": float((means < 0).mean()),
                     "nw_t": fr.newey_west_t(ic)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "ic_bootstrap.csv", index=False)
    cross = int(((df["ci_lo"] <= 0) & (df["ci_hi"] >= 0)).sum())
    print(f"  [3/7] bootstrap 完成，{cross} 个因子的 95% 区间跨 0（口径：CI 含 0，不是 share_neg>0）")


# ---------------------------------------------------------------- P1-4 容量
def capacity(uni_map, dates, close):
    qv = fe.build_quote_volume_30d()
    rows = []
    for t in dates[::21]:
        pool = sorted(uni_map.get(str(t.to_period("M")), ()))
        if not pool:
            continue
        v = qv.loc[t].reindex(pool).astype(float).dropna() if t in qv.index else pd.Series(dtype=float)
        if len(v) < 5:
            continue
        w = 1.0 / min(10, len(v))
        # 假设单币不超过当日成交额 1%（保守），权重 w → AUM 上限 = ADV*1% / w
        rows.append({"date": t, "pool_n": len(pool), "adv_med": float(v.median()),
                     "adv_p10": float(v.quantile(0.10)),
                     "aum_cap_1pct": float(v.quantile(0.10) * 0.01 / w),
                     "aum_cap_5pct": float(v.quantile(0.10) * 0.05 / w)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "capacity.csv", index=False)
    print(f"  [4/7] 容量：AUM 上限（1% 参与率）中位数 ${df['aum_cap_1pct'].median()/1e6:.1f}M")


# ---------------------------------------------------------------- P1-7 持有期桥
def holding_bridge(pool, close, uni_map, dates):
    fwd = fr.forward_returns(close, horizons=(1, 3, 7, 14))
    rows = []
    for name in ["parkinson_30d", "vol_30d", "tail_count_30d", "amihud_60d"]:
        s = fr.xs_zscore(pool[name]) * -1.0
        for k in (1, 3, 7, 14):
            ic = fr.daily_ic(s, fwd[k], uni_map, dates)
            rows.append({"factor": name, "horizon": k, "ic_overlap": float(ic.mean()),
                         "icir": fr.icir(ic), "nw_t": fr.newey_west_t(ic, max_lag=10)})
        # 只在每 3 日调仓点取样（非重叠）
        sub = [t for i, t in enumerate(dates) if i % 3 == 0]
        ic3 = fr.daily_ic(s, fwd[3], uni_map, sub)
        rows.append({"factor": name, "horizon": 3, "ic_overlap": float(ic3.mean()),
                     "icir": fr.icir(ic3), "nw_t": fr.newey_west_t(ic3, max_lag=10),
                     "note": "3D_nonoverlap"})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "holding_bridge.csv", index=False)
    print("  [5/7] 持有期桥梁完成")


# ---------------------------------------------------------------- P2-8 beta 归因
def beta_attr(uni_map, dates):
    tp = ARTIFACTS / "stage2_portfolio" / "trades" / "holdings_daily.csv"
    h = pd.read_csv(tp, index_col=0, parse_dates=True).reset_index()
    kl = dl.load_klines()
    close = kl.pivot(index="date", columns="symbol", values="close").sort_index()
    ret = close.pct_change(fill_method=None)
    btc = ret["BTCUSDT"].reindex(pd.DatetimeIndex(dates)).fillna(0.0)

    w = h.pivot_table(index="date", columns="symbol", values="weight", aggfunc="sum").fillna(0.0)
    w = w.reindex(pd.DatetimeIndex(dates)).fillna(0.0)
    port_ret = (w * ret.reindex(index=w.index, columns=w.columns).fillna(0.0)).sum(axis=1)

    win = 60
    beta_t = port_ret.rolling(win).cov(btc) / btc.rolling(win).var()
    alpha_t = port_ret - beta_t * btc
    out = pd.DataFrame({"port_ret": port_ret, "btc_ret": btc, "beta60": beta_t,
                        "beta_contrib": beta_t * btc, "alpha": alpha_t}).dropna()
    out.index.name = "date"
    out.to_csv(OUT / "beta_attr.csv")
    print(f"  [6/7] beta 归因：平均 β {out['beta60'].mean():.2f}；"
          f"简单逐日和（非对数、非复利）β {out['beta_contrib'].sum():.2f} / α {out['alpha'].sum():.2f}"
          f"——报告用对数口径，见 report_tables/beta_attr_summary.csv")


# ---------------------------------------------------------------- P0-2 试验次数与 DSR
def trials(grid):
    # 试验次数不再手写：由 trials_ledger 逐项求和（见 audit/ledger.py）
    from crypto_mf.audit import ledger as lg

    led = lg.build_ledger()
    total = int(led.loc[led["group"] == "合计", "count"].iloc[0])
    n_factor_tests = int(led.loc[led["group"] == "因子单因子检验", "count"].iloc[0])
    n_param_trials = total - n_factor_tests

    s = pd.read_csv(ARTIFACTS / "stage2_portfolio" / "final" / "summary.csv").iloc[0]
    nav = pd.read_csv(ARTIFACTS / "stage2_portfolio" / "final" / "nav.csv",
                      index_col=0, parse_dates=True)["net_ret"]
    sr_ann = float(s["sharpe"])
    n = len(nav)
    skew = float(nav.skew())
    kurt = float(nav.kurt()) + 3.0     # pandas kurt 是「超额」峰度，公式要非超额
    # Bailey & Lopez de Prado (2014)：expected max Sharpe under N trials
    # 量纲必须统一：sr0 是「单期」Sharpe，故观测 SR 也要折成单期，否则 DSR 被抬到 1.0。
    sr = sr_ann / math.sqrt(365)
    e = 0.5772156649
    z = (1 - e) * _norm_ppf(1 - 1 / total)
    sr0 = math.sqrt(1.0 / n) * z
    num = (sr - sr0) * math.sqrt(n - 1)
    den = math.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)
    dsr = _norm_cdf(num / den) if den > 0 else np.nan

    row = {"n_factor_tests": n_factor_tests, "n_param_trials": n_param_trials,
           "n_total": total, "sharpe_obs": sr_ann, "sharpe_daily": sr,
           "sharpe_expected_max_daily": sr0, "sharpe_expected_max_ann": sr0 * math.sqrt(365),
           "dsr": dsr, "n_days": n}
    pd.DataFrame([row]).to_csv(OUT / "trials.csv", index=False)
    print(f"  [7/7] 试验数 {total}（账本求和），观测年化 Sharpe {sr_ann:.3f}，"
          f"N 次试验下期望最大单期 {sr0:.4f}（年化 {sr0 * math.sqrt(365):.3f}），DSR {dsr:.4f}")


def _norm_cdf(x):
    return 0.5 * math.erfc(-x / math.sqrt(2))


def _norm_ppf(p):
    # Acklam 近似
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    pl, ph = 0.02425, 1 - 0.02425
    if p < pl:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > ph:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


def main():
    print("=" * 90)
    print("严格化补强：walk-forward / 五控中性化 / bootstrap / 容量 / 持有期桥 / beta 归因 / DSR")
    print("=" * 90)
    uni_map = dl.universe_by_month()
    dates = dl.trading_dates()
    alpha, close = s3._build_alpha_factors()
    fund_z = fl.xs_zscore_mad(fl.build_funding_cost())
    pool, _ = fr.build_pool()
    fwd1 = fr.forward_returns(close, horizons=(1,))[1]

    grid, _ = walkforward(alpha, fund_z, uni_map, dates)
    neutralize5(pool, fwd1, uni_map, dates, close)
    bootstrap_ic(pool, fwd1, uni_map, dates)
    capacity(uni_map, dates, close)
    holding_bridge(pool, close, uni_map, dates)
    beta_attr(uni_map, dates)
    trials(grid)
    print(f"\n[归档] {OUT}")


if __name__ == "__main__":
    main()
