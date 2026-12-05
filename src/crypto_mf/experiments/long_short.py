"""实验 · 换表达：long-short 与 beta-neutral（不问「能不能赚」，只问「alpha 还在不在」）。

背景
----
主链是 long-only 满仓。全样本 56%、后段 78% 的毛对数收益来自 beta，
alpha 只体现为「同池持仓 vs 未持仓」的相对收益（约 +28pp）。
本实验把同一个 score 换成净敞口 0 的表达，检验 alpha 是否独立存在。

三个变体
--------
1. LS_eq   ：TopK 做多 / BottomK 做空，等权，两腿各 0.5 → gross 1.0、净敞口 0
2. LS_beta ：两腿内部按 1/β 加权，使每腿 β 暴露精确等于 ±0.5 → 净 β = 0
             （权重按 c=0.5/n 归一，故每腿 gross 略偏离 0.5，实测值一并报告）
3. LS_g2   ：同 LS_eq 但两腿各 1.0 → gross 2.0（对照杠杆效应；Sharpe 对杠杆不变）

口径完全复用主链
----------------
同一 score（z_park + z_vol + 0.5·z_tail − λ·z_funding）、同一 K=min(10,M/3)、
同一 buffer 2.0、同一 3D 调仓、同一 0.09% 单边成本、funding 按持仓符号计入
（空头在 funding>0 时收钱）。t 收盘信号 → t+1 开盘成交，无前视。

已知简化（必须随结论一起读）
--------------------------
1) 不模拟保证金与强平：空头被轧空时的爆仓风险不在收益里。
2) 不模拟借币/做空可得性：假设所有池内永续都能按市价做空。
3) 成本只按目标权重变动计，未计权重漂移的隐性再平衡。

运行：PYTHONPATH=src python -m crypto_mf.experiments.long_short
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from crypto_mf.data import loader as dl
from crypto_mf.portfolio import construction as port
from crypto_mf.portfolio import backtest as bt
from crypto_mf.experiments.stage2_portfolio import baseline as s3
from crypto_mf.experiments.stage2_portfolio import funding_lambda as fl
from crypto_mf.experiments.stage2_portfolio import rebalance_buffer as rb
from crypto_mf import config as cfg
from crypto_mf.paths import ARTIFACTS

MAX_K, MIN_K, DENOM = s3.MAX_K, s3.MIN_K, s3.DENOM
TAIL_WEIGHT = s3.TAIL_WEIGHT
LAMBDA, FREQ, BUFFER = cfg.FUNDING_LAMBDA, cfg.FREQ, cfg.BUFFER


# ---------------------------------------------------------------- beta 面板
def beta_panel(close: pd.DataFrame, window: int = 60) -> pd.DataFrame:
    """60D 滚动 β（对 BTCUSDT），与 factors/research.py 的残差收益口径一致。"""
    ret = close.pct_change(fill_method=None)
    btc = ret["BTCUSDT"]
    m_r, m_b = ret.rolling(window).mean(), btc.rolling(window).mean()
    cov = ret.sub(m_r).mul(btc.sub(m_b), axis=0).rolling(window).mean()
    var = (btc.sub(m_b) ** 2).rolling(window).mean()
    return cov.div(var, axis=0)


# ---------------------------------------------------------------- 目标权重
def _score(alpha: dict, fund_z: pd.DataFrame, t, pool, lam: float):
    comp = None
    for name, panel in alpha.items():
        if t not in panel.index:
            continue
        row = panel.loc[t].reindex(pool).astype(float)
        w = TAIL_WEIGHT if name == "tail_count_30d" else 1.0
        comp = row * w if comp is None else comp + row * w
    if comp is None:
        return None
    if lam > 0 and t in fund_z.index:
        comp = comp - lam * fund_z.loc[t].reindex(pool).astype(float).fillna(0.0)
    return comp.replace([np.inf, -np.inf], np.nan).dropna()


def _pick(ranked, cur, k, gate):
    """buffer 选币：旧持仓仍在 gate 内则保留，空缺按 ranks 顺序补。"""
    keep = [s for s in ranked[:gate] if s in set(cur)][:k]
    fill = [s for s in ranked if s not in set(keep)][: k - len(keep)]
    return keep + fill


def generate_ls_targets(alpha, fund_z, uni_map, dates, lam, freq, buffer_mult,
                        beta: pd.DataFrame | None = None, gross: float = 1.0):
    """生成多空目标权重。beta 不为 None 时按 1/β 加权并让每腿 β 暴露 = ±gross/2。"""
    cols = sorted({s for p in uni_map.values() for s in p})
    out = pd.DataFrame(0.0, index=pd.DatetimeIndex(list(dates)), columns=cols)
    cur_l: list[str] = []
    cur_s: list[str] = []
    prev = pd.Series(0.0, index=cols)
    half = gross / 2.0
    diag = []

    for i, t in enumerate(dates):
        if i % freq != 0:
            out.loc[t] = prev
            continue
        pool = sorted(uni_map.get(str(t.to_period("M")), ()))
        comp = _score(alpha, fund_z, t, pool, lam) if pool else None
        if comp is None or comp.empty:
            out.loc[t] = prev
            continue
        k = min(MAX_K, len(comp) // DENOM)
        if k < MIN_K:
            out.loc[t] = prev
            continue

        ranked = comp.sort_values(ascending=False).index
        gate = int(np.ceil(k * buffer_mult))
        longs = _pick(ranked, cur_l, k, gate)
        shorts = _pick(ranked[::-1], cur_s, k, gate)
        both = set(longs) & set(shorts)
        if both:
            longs = [s for s in longs if s not in both]
            shorts = [s for s in shorts if s not in both]

        row = pd.Series(0.0, index=cols)
        if beta is not None and t in beta.index:
            b = beta.loc[t].reindex(cols).astype(float).clip(0.3, 3.0).fillna(1.0)
            if longs and shorts:
                # 两腿等权，但空头腿按 β 比例放大，使 Σw·β 恰好为 0
                b_l, b_s = float(b[longs].mean()), float(b[shorts].mean())
                s = float(np.clip(half * b_l / max(b_s, 1e-6), 0.25, 0.75))
                row[longs] = half / len(longs)
                row[shorts] = -s / len(shorts)
            else:
                if longs:
                    row[longs] = half / len(longs)
                if shorts:
                    row[shorts] = -half / len(shorts)
            diag.append((t, float((row * b).sum()), float(row[row > 0].sum()),
                         float(-row[row < 0].sum())))
        else:
            if longs:
                row[longs] = half / len(longs)
            if shorts:
                row[shorts] = -half / len(shorts)
            diag.append((t, np.nan, float(row[row > 0].sum()), float(-row[row < 0].sum())))

        out.loc[t] = row
        cur_l, cur_s = longs, shorts
        prev = row

    return out, pd.DataFrame(diag, columns=["date", "design_beta", "gross_long", "gross_short"]).set_index("date")


# ---------------------------------------------------------------- 统计
def hac_ols(y: np.ndarray, X: np.ndarray, lag: int = 5):
    """OLS + Newey-West(lag) 标准误；返回 (coef, se, t)。"""
    n, k = X.shape
    xtx_inv = np.linalg.inv(X.T @ X)
    coef = xtx_inv @ X.T @ y
    u = y - X @ coef
    xu = X * u[:, None]
    S = xu.T @ xu
    for L in range(1, lag + 1):
        w = 1.0 - L / (lag + 1.0)
        G = xu[L:].T @ xu[:-L]
        S += w * (G + G.T)
    V = xtx_inv @ S @ xtx_inv
    se = np.sqrt(np.diag(V))
    return coef, se, coef / se


def stats(res: dict, btc_ret: pd.Series, label: str) -> dict:
    nav, net = res["nav"], res["net_ret"]
    n = len(nav)
    ann = nav.iloc[-1] ** (365.0 / n) - 1.0
    sd = net.std(ddof=1)
    y = net.values.astype(float)
    n_bad = int((~np.isfinite(y)).sum())
    if n_bad:
        print(f"    [warn] {label}: net_ret 含 {n_bad} 个非有限值，已置 0")
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    X = np.column_stack([np.ones(n), btc_ret.values.astype(float)])
    coef, se, t = hac_ols(y, X, lag=5)
    return {
        "variant": label,
        "nav_end": float(nav.iloc[-1]),
        "total_ret": float(nav.iloc[-1] - 1.0),
        "ann_ret": float(ann),
        "ann_vol": float(sd * np.sqrt(365)),
        "sharpe": float(net.mean() / sd * np.sqrt(365)),
        "max_dd": float((nav / nav.cummax() - 1.0).min()),
        "turnover_1side": float(res["turnover"].mean() / 2.0),
        "cost_sum": float(res["cost"].sum()),
        "funding_sum": float(res["funding_pnl"].sum()),
        "beta": float(coef[1]),
        "alpha_ann": float(coef[0] * 365),
        "alpha_t_nw": float(t[0]),
        "corr_btc": float(net.corr(btc_ret)),
        "max_abs_ret": float(np.abs(y).max()),
    }


def funding_split(pos: pd.DataFrame, dates) -> tuple[float, float]:
    """多腿/空腿各自付收的 funding（现金口径累加）。"""
    fund = dl.load_funding_daily().pivot(
        index="date", columns="symbol", values="funding_sum_1d").sort_index()
    f = fund.reindex(index=dates, columns=pos.columns).fillna(0.0)
    long_leg = float((-(pos.clip(lower=0.0) * f)).sum().sum())
    short_leg = float((-(pos.clip(upper=0.0) * f)).sum().sum())
    return long_leg, short_leg


def segment(res: dict, start: str) -> dict:
    """子区间：净值口径收益 / Sharpe / 回撤。"""
    nav, net = res["nav"], res["net_ret"]
    seg = nav[nav.index >= pd.Timestamp(start)]
    base = float(nav[nav.index < pd.Timestamp(start)].iloc[-1])
    n = net[net.index >= pd.Timestamp(start)]
    sd = n.std(ddof=1)
    return {
        "ret": float(seg.iloc[-1] / base - 1.0),
        "sharpe": float(n.mean() / sd * np.sqrt(365)),
        "max_dd": float((seg / seg.cummax() - 1.0).min()),
    }


# ---------------------------------------------------------------- 主流程
def main() -> None:
    print("=" * 100)
    print("实验 · 换表达：long-short / beta-neutral（同一 score，只换持仓方向）")
    print("=" * 100)

    uni_map = dl.universe_by_month()
    dates = dl.trading_dates()
    alpha, close = s3._build_alpha_factors()
    fund_z = fl.xs_zscore_mad(fl.build_funding_cost())
    beta = beta_panel(close)
    btc_ret = close["BTCUSDT"].pct_change(fill_method=None).reindex(dates).fillna(0.0)
    print(f"[口径] {dates[0].date()} ~ {dates[-1].date()}（{len(dates)} 天）；"
          f"λ={LAMBDA} / {FREQ}D / buffer={BUFFER}")

    variants: dict[str, pd.DataFrame] = {}
    diags: dict[str, pd.DataFrame] = {}

    variants["LO_main"] = rb.generate_targets(alpha, fund_z, uni_map, dates, LAMBDA, FREQ, BUFFER)
    variants["LS_eq"], diags["LS_eq"] = generate_ls_targets(
        alpha, fund_z, uni_map, dates, LAMBDA, FREQ, BUFFER, None, gross=1.0)
    variants["LS_beta"], diags["LS_beta"] = generate_ls_targets(
        alpha, fund_z, uni_map, dates, LAMBDA, FREQ, BUFFER, beta, gross=1.0)
    variants["LS_g2"], diags["LS_g2"] = generate_ls_targets(
        alpha, fund_z, uni_map, dates, LAMBDA, FREQ, BUFFER, None, gross=2.0)

    rows, navs, segs = [], {}, {}
    for label, tg in variants.items():
        pos = port.build_positions(tg)
        res = bt.run_backtest(pos, dates)
        r = stats(res, btc_ret, label)
        fl_leg, fs_leg = funding_split(pos, dates)
        r["funding_long_leg"], r["funding_short_leg"] = fl_leg, fs_leg
        rows.append(r)
        navs[label] = res["nav"]
        segs[label] = segment(res, cfg.OOS_START)
        width = (tg.abs() > 1e-9).sum(axis=1).replace(0, np.nan)
        print(f"  {label:8s} 净值 {r['nav_end']:.4f} / Sharpe {r['sharpe']:.3f} / "
              f"回撤 {r['max_dd']:.2%} / β {r['beta']:.2f} / 平均持仓 {width.mean():.1f} / "
              f"最大单日 |ret| {r['max_abs_ret']:.4f}")

    df = pd.DataFrame(rows)

    # 两腿 β 水平（只在调仓日）
    leg = []
    for label in ("LS_eq", "LS_beta"):
        d = diags[label].dropna()
        if d.empty:
            leg.append((label, np.nan, np.nan))
            continue
        leg.append((label, float(d["gross_long"].mean()), float(d["gross_short"].mean())))
    leg_beta = []
    for label in ("LS_eq", "LS_beta"):
        tg = variants[label]
        reb = np.arange(len(dates)) % FREQ == 0
        bb = beta.reindex(dates).where(pd.Series(reb, index=dates), np.nan)
        pos_b = ((tg * bb).sum(axis=1) / tg.abs().sum(axis=1).replace(0, np.nan))
        leg_beta.append((label, float(pos_b.dropna().mean())))

    df = df.merge(pd.DataFrame(leg, columns=["variant", "gross_long", "gross_short"]), on="variant", how="left")
    df = df.merge(pd.DataFrame(leg_beta, columns=["variant", "design_beta_avg"]), on="variant", how="left")
    for k, v in segs.items():
        df.loc[df.variant == k, ["oos_ret", "oos_sharpe", "oos_dd"]] = [v["ret"], v["sharpe"], v["max_dd"]]

    print()
    print("=" * 100)
    print("主表（同一 score / 同一成本；alpha 为对 BTC 的 CAPM 截距，t 值用 Newey-West lag5）")
    print("=" * 100)
    hdr = (f"  {'变体':<9s}{'净值':>8s}{'总收益':>10s}{'年化':>8s}{'波动':>8s}{'Sharpe':>8s}"
           f"{'回撤':>9s}{'换手/日':>8s}{'成本':>7s}{'funding':>9s}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for _, r in df.iterrows():
        print(f"  {r['variant']:<9s}{r['nav_end']:>8.4f}{r['total_ret']:>10.2%}{r['ann_ret']:>8.2%}"
              f"{r['ann_vol']:>8.2%}{r['sharpe']:>8.3f}{r['max_dd']:>9.2%}"
              f"{r['turnover_1side']:>8.2%}{r['cost_sum']:>7.2%}{r['funding_sum']:>9.2%}")

    print()
    print("=" * 100)
    print("alpha 检验：净敞口归零后，截距还在不在")
    print("=" * 100)
    print(f"  {'变体':<9s}{'β':>7s}{'α 年化':>10s}{'α t(NW5)':>11s}{'与 BTC 相关':>12s}    判定")
    print("  " + "-" * 78)
    for _, r in df.iterrows():
        if abs(r["alpha_t_nw"]) >= 2.0:
            verdict = "α 显著非零"
        elif abs(r["alpha_t_nw"]) >= 1.5:
            verdict = "边缘，不足以下结论"
        else:
            verdict = "α 不可区分于 0"
        print(f"  {r['variant']:<9s}{r['beta']:>7.3f}{r['alpha_ann']:>10.2%}{r['alpha_t_nw']:>11.2f}"
              f"{r['corr_btc']:>12.2f}    {verdict}")

    print()
    print("=" * 100)
    print(f"封存期（{cfg.OOS_START} 起）—— 主链死在这里，多空有没有活下来")
    print("=" * 100)
    print(f"  {'变体':<9s}{'收益':>10s}{'Sharpe':>9s}{'最大回撤':>10s}")
    print("  " + "-" * 40)
    for _, r in df.iterrows():
        print(f"  {r['variant']:<9s}{r['oos_ret']:>10.2%}{r['oos_sharpe']:>9.3f}{r['oos_dd']:>10.2%}")

    out = ARTIFACTS / "long_short"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "variants.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(navs).to_csv(out / "nav.csv")
    print(f"\n[归档] {out / 'variants.csv'}")
    print(f"[归档] {out / 'nav.csv'}")


if __name__ == "__main__":
    main()
