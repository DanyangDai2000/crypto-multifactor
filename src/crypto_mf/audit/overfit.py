"""多重检验补强：White Reality Check / Hansen SPA / PBO（CSCV）。

回应评审「尚未完成 RC / SPA / PBO」：本模块把 48 组参数网格（λ × freq × buffer）
的日收益矩阵当作「一组候选策略」，在其上做三项检验：

  RC  (White 2000)       H0：48 个候选里没有任何一个优于基准；统计量 V = max_k √T·f̄_k
  SPA (Hansen 2005)      同上但 studentize + recenter，对「含劣质候选」更稳健
  PBO (Bailey et al.)    CSCV：把 T 切成 S 段，枚举 S/2 段做 IS、其余做 OOS，
                         统计「IS 最优」在 OOS 落到后半的概率

基准三档：0（绝对收益）/ 同池等权 / BTC。前两档回答「有没有 alpha」，
BTC 一档回答「能不能替代持有 BTC」。

输出：artifacts/rigor/overfit/
  cand_stats.csv       48 组候选的样本统计（Sharpe / 净值 / 回撤）
  rc_spa.csv           3 基准 × 2 方法的检验结果
  pbo.csv              CSCV 结果（PBO、IS 最优的 OOS 分布）
  cscv_detail.csv      924 个组合的逐组合结果（可逐行核对）

运行：.venv/bin/python scripts/run_stage.py audit（在 rigor 之后）
      .venv/bin/python -c "from crypto_mf.audit import overfit; overfit.main()"
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd

from crypto_mf.data import loader as dl
from crypto_mf.experiments.stage2_portfolio import funding_lambda as fl
from crypto_mf.experiments.stage2_portfolio import rebalance_buffer as rb
from crypto_mf.experiments.stage2_portfolio import baseline as s3
from crypto_mf.portfolio import construction as port
from crypto_mf.portfolio import backtest as bt
from crypto_mf.paths import ARTIFACTS

OUT = ARTIFACTS / "rigor" / "overfit"
OUT.mkdir(parents=True, exist_ok=True)

RIGOR = ARTIFACTS / "rigor"
NETS_FILE = RIGOR / "walkforward_nets.csv"

# 与 rigor.walkforward 的网格保持一致（48 组：4 × 3 × 4）
LAMBDAS = [0.0, 1.0, 2.0, 3.0]
FREQS = [1, 3, 7]
BUFFERS = [1.0, 1.5, 2.0, 2.5]

N_BOOT = 1000          # bootstrap 次数
MEAN_BLOCK = 21        # stationary bootstrap 的平均块长（≈ 一个月）
S_CSCV = 12            # CSCV 切段数（C(12,6)=924 组合）
SEED = 20261201


# ------------------------------------------------------------------ 候选矩阵
def candidate_matrix(alpha, fund_z, uni_map, dates) -> pd.DataFrame:
    """48 组参数网格的日净收益矩阵 T×48。"""
    cols = {}
    for lam, fq, bm in itertools.product(LAMBDAS, FREQS, BUFFERS):
        tg = rb.generate_targets(alpha, fund_z, uni_map, dates, lam, fq, bm)
        res = bt.run_backtest(port.build_positions(tg), dates)
        cols[f"lam{lam:g}_f{fq}_b{bm:g}"] = res["net_ret"].values
    df = pd.DataFrame(cols, index=pd.DatetimeIndex(dates))
    df.index.name = "date"
    return df


def load_matrix(alpha, fund_z, uni_map, dates) -> pd.DataFrame:
    """优先复用 rigor.walkforward 落盘的矩阵，避免重复回测。"""
    if NETS_FILE.exists():
        df = pd.read_csv(NETS_FILE, index_col=0, parse_dates=True)
        if df.shape[1] == len(LAMBDAS) * len(FREQS) * len(BUFFERS) and len(df) == len(dates):
            return df
    return candidate_matrix(alpha, fund_z, uni_map, dates)


# ------------------------------------------------------------------ 基准
def benchmark_series(close: pd.DataFrame, uni_map: dict, dates) -> pd.DataFrame:
    """同池等权 / BTC 两个基准的日收益。同池等权 = 每月池内等权、日度再平衡近似。"""
    ret1 = close.pct_change(fill_method=None)
    idx = pd.DatetimeIndex(dates)
    pool_ret = pd.Series(0.0, index=idx)
    for t in idx:
        pool = uni_map.get(t.strftime("%Y-%m"))
        if not pool:
            continue
        # uni_map 的 value 是 set，直接遍历的列顺序随 PYTHONHASHSEED 变化；
        # 排序后再求均值，保证逐位可复现（等权语义不受影响）。
        cols = sorted(c for c in pool if c in ret1.columns)
        if not cols:
            continue
        v = ret1.loc[t, cols].dropna()
        if len(v):
            pool_ret.loc[t] = float(v.mean())
    btc = ret1["BTCUSDT"].reindex(idx).fillna(0.0) if "BTCUSDT" in ret1.columns else pd.Series(0.0, index=idx)
    return pd.DataFrame({"zero": 0.0, "pool": pool_ret, "btc": btc}, index=idx)


# ------------------------------------------------------------------ bootstrap
def stationary_index(T: int, n_boot: int, mean_block: float, rng) -> np.ndarray:
    """Politis-Romano stationary bootstrap 的下标矩阵（B×T）。

    几何分布抽样得到块长，块内连续、块间独立；拼到长度 ≥ T 后截断。
    """
    p = 1.0 / max(1.0, mean_block)
    chunk = max(8, int(T / max(1.0, mean_block) * 0.5))
    out = np.empty((n_boot, T), dtype=np.int32)
    for b in range(n_boot):
        pieces, total = [], 0
        while total < T:
            lens = rng.geometric(p, size=chunk)
            starts = rng.integers(0, T, size=chunk)
            seg = np.concatenate([(s + np.arange(L)) % T for s, L in zip(starts, lens)])
            pieces.append(seg)
            total += len(seg)
        out[b] = np.concatenate(pieces)[:T]
    return out


def _sharpe(x: np.ndarray) -> float:
    sd = x.std(ddof=1)
    return float(x.mean() / sd * math.sqrt(365)) if sd > 0 else np.nan


def reality_check(d: np.ndarray, idx_boot: np.ndarray) -> tuple:
    """White Reality Check。d: T×N 的超额收益矩阵。返回 (V, p)。"""
    T, N = d.shape
    f_bar = d.mean(axis=0)
    V = float(np.sqrt(T) * np.nanmax(f_bar))
    cnt = 0
    for b in range(len(idx_boot)):
        db = d[idx_boot[b]]
        v = float(np.sqrt(T) * np.nanmax(db.mean(axis=0) - f_bar))
        if v > V:
            cnt += 1
    return V, (cnt + 1) / (len(idx_boot) + 1)


def spa_test(d: np.ndarray, idx_boot: np.ndarray) -> tuple:
    """Hansen SPA（consistent p）。studentize + recenter。"""
    T, N = d.shape
    f_bar = d.mean(axis=0)
    omega = d.std(axis=0, ddof=1)
    omega = np.where(omega > 0, omega, np.nan)
    t_stat = np.sqrt(T) * f_bar / omega
    V = float(max(0.0, np.nanmax(t_stat)))
    g = d - np.maximum(0.0, f_bar)[None, :]        # recenter 到最不利的 H0
    cnt = 0
    for b in range(len(idx_boot)):
        gb = g[idx_boot[b]]
        v = float(max(0.0, np.nanmax(np.sqrt(T) * gb.mean(axis=0) / omega)))
        if v > V:
            cnt += 1
    return V, (cnt + 1) / (len(idx_boot) + 1)


# ------------------------------------------------------------------ PBO / CSCV
def cscv_pbo(net: pd.DataFrame, S: int = S_CSCV) -> tuple:
    """Bailey-Borwein-Lopez de Prado-Zhu (2017) CSCV。返回 (summary dict, detail df)。"""
    M = net.values
    T, N = M.shape
    seg = T // S
    if seg < 2:
        return {}, pd.DataFrame()
    blocks = [M[i * seg:(i + 1) * seg] for i in range(S)]
    combos = list(itertools.combinations(range(S), S // 2))
    lam_recs = []
    for combo in combos:
        is_idx = list(combo)
        oos_idx = [i for i in range(S) if i not in combo]
        IS = np.vstack([blocks[i] for i in is_idx])
        OOS = np.vstack([blocks[i] for i in oos_idx])
        is_sh = np.array([_sharpe(IS[:, k]) for k in range(N)])
        oos_sh = np.array([_sharpe(OOS[:, k]) for k in range(N)])
        if np.all(np.isnan(is_sh)) or np.all(np.isnan(oos_sh)):
            continue
        n_star = int(np.nanargmax(is_sh))
        # 相对秩：1 = OOS 最差，N = OOS 最好
        order = np.argsort(np.argsort(oos_sh)) + 1
        w = float(order[n_star]) / (N + 1)
        lam = math.log(w / (1 - w)) if 0 < w < 1 else np.nan
        lam_recs.append({
            "is_segs": "-".join(str(i) for i in is_idx),
            "n_star": net.columns[n_star],
            "is_sharpe": float(is_sh[n_star]),
            "oos_sharpe": float(oos_sh[n_star]),
            "oos_rank": int(order[n_star]),
            "oos_rank_pct": w,
            "logit": lam,
        })
    det = pd.DataFrame(lam_recs)
    if det.empty:
        return {}, det
    pbo = float((det["logit"] <= 0).mean())
    summ = {
        "S": S,
        "n_combos": len(det),
        "T": T,
        "N": N,
        "pbo": pbo,
        "mean_is_sharpe": float(det["is_sharpe"].mean()),
        "mean_oos_sharpe": float(det["oos_sharpe"].mean()),
        "median_oos_rank_pct": float(det["oos_rank_pct"].median()),
        "is_best_oos_sharpe_p25": float(det["oos_sharpe"].quantile(0.25)),
        "is_best_oos_sharpe_median": float(det["oos_sharpe"].median()),
        "is_best_oos_sharpe_p75": float(det["oos_sharpe"].quantile(0.75)),
        "prob_oos_sharpe_negative": float((det["oos_sharpe"] < 0).mean()),
        "deg_rate": float((det["oos_sharpe"] < det["is_sharpe"]).mean()),
    }
    return summ, det


# ------------------------------------------------------------------ main
def main() -> None:
    print("=" * 100)
    print("多重检验补强：Reality Check / SPA / PBO（48 组参数网格，非全 617 次试验）")
    print("=" * 100)

    uni_map = dl.universe_by_month()
    dates = dl.trading_dates()
    alpha, close = s3._build_alpha_factors()
    fund_z = fl.xs_zscore_mad(fl.build_funding_cost())

    net = load_matrix(alpha, fund_z, uni_map, dates)
    print(f"[1/4] 候选矩阵 {net.shape[0]} 天 × {net.shape[1]} 组"
          f"（源自 {NETS_FILE.name if NETS_FILE.exists() else '现场回测'}）")

    stats = pd.DataFrame({
        "strategy": net.columns,
        "sharpe": [_sharpe(net[c].values) for c in net.columns],
        "mean_daily": net.mean().values,
        "nav": [(1 + net[c]).prod() for c in net.columns],
        "max_dd": [float(((1 + net[c]).cumprod() / (1 + net[c]).cumprod().cummax() - 1).min())
                   for c in net.columns],
    }).sort_values("sharpe", ascending=False)
    stats.to_csv(OUT / "cand_stats.csv", index=False, encoding="utf-8-sig")
    print(f"      样本内 Sharpe {stats['sharpe'].min():.3f} ~ {stats['sharpe'].max():.3f}"
          f"（最优 {stats.iloc[0]['strategy']}）")

    bench = benchmark_series(close, uni_map, dates)
    rng = np.random.default_rng(SEED)
    idx_boot = stationary_index(len(net), N_BOOT, MEAN_BLOCK, rng)

    rows = []
    for bname in ["zero", "pool", "btc"]:
        d = net.values - bench[bname].values[:, None]
        V_rc, p_rc = reality_check(d, idx_boot)
        V_spa, p_spa = spa_test(d, idx_boot)
        best = net.columns[int(np.nanargmax(d.mean(axis=0)))]
        rows.append({
            "benchmark": bname, "n_strategies": net.shape[1], "T": len(net),
            "rc_V": V_rc, "rc_p": p_rc,
            "spa_V": V_spa, "spa_p_consistent": p_spa,
            "best_strategy": best,
            "best_excess_ann": float(np.nanmax(d.mean(axis=0)) * 365),
            "best_excess_sharpe": _sharpe(d[:, int(np.nanargmax(d.mean(axis=0)))]),
        })
        print(f"[2/4] 基准 {bname:<5s} RC p={p_rc:.3f}  SPA p={p_spa:.3f}  "
              f"最优 {best} 超额年化 {rows[-1]['best_excess_ann']:+.2%}")
    rc = pd.DataFrame(rows)
    rc.to_csv(OUT / "rc_spa.csv", index=False, encoding="utf-8-sig")

    summ, det = cscv_pbo(net, S_CSCV)
    if summ:
        pd.DataFrame([summ]).to_csv(OUT / "pbo.csv", index=False, encoding="utf-8-sig")
        det.to_csv(OUT / "cscv_detail.csv", index=False, encoding="utf-8-sig")
        print(f"[3/4] PBO = {summ['pbo']:.3f}（{summ['n_combos']} 组合，S={S_CSCV}）；"
              f"IS 最优的 OOS Sharpe 中位 {summ['is_best_oos_sharpe_median']:.3f}，"
              f"退化率 {summ['deg_rate']:.1%}")
    print("[4/4] 输出 →", OUT)


if __name__ == "__main__":
    main()
