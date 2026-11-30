"""因子研究公共库（对应报告第3章：因子预测力研究）。

设计原则
--------
1. **一个因子池 = 37 个**：21 基础（OHLCV + funding 直接聚合）+ 16 扩展（残差 / 风险调整 /
   波动变化 / 尾部 / 量比 / 拥挤 / 年龄）。扩展因子早期只打印到终端，现在统一进
   `artifacts/stage1_factor/`。
2. **预处理只做横截面 z-score，不做 winsorize**。Rank IC 只依赖排序，极值截断对结果影响
   极小，而多一套预处理只会让两组因子不可比。旧版扩展脚本额外做了 MAD 3σ，导致
   `age_days` / `tail_count_30d` 的 IC 与基础批次差 0.003，本版统一取消。
3. **方向**：基础因子给经济先验方向（`DIRECTION`）；扩展因子不预设，用全样本 IC 符号
   对齐，并在输出里单列 `align_sign`，避免「原始符号」与「对齐后」混着读。
4. 无前视：`fwd_kd[t] = close[t+k] / close[t] - 1`，因子只用 t 日及之前的数据。

所有下游脚本（打分 / 分组 / 中性化 / 评级）都从这里取函数，不再各自复制一份。
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


from crypto_mf.data import loader as dl
from crypto_mf.factors import engine as fe

MIN_SAMPLES = 10          # 单日横截面最少有效样本
BTC = "BTCUSDT"
ETH = "ETHUSDT"

# ---------------------------------------------------------------- 因子元数据
# direction: +1 值越大越好 / -1 值越小越好 / 0 不预设（扩展因子按全样本 IC 符号对齐）
DIRECTION: Dict[str, int] = {
    "ret_1d": -1, "ret_3d": -1, "ret_7d": -1, "ret_14d": -1, "ret_30d": -1,
    "vol_14d": -1, "vol_30d": -1, "downside_vol_30d": -1,
    "parkinson_30d": -1, "parkinson_60d": -1,
    "volume_7d": -1, "volume_30d": -1,
    "quote_volume_7d": +1, "quote_volume_30d": +1,
    "amihud_30d": -1, "amihud_60d": -1,
    "funding_sum_1d": +1, "funding_sum_3d": +1, "funding_sum_7d": +1,
    "funding_change": +1, "funding_z_30d": +1,
}

CATEGORY: Dict[str, str] = {}
for _n in ("ret_1d", "ret_3d", "ret_7d", "ret_14d", "ret_30d"):
    CATEGORY[_n] = "momentum"
for _n in ("vol_14d", "vol_30d", "downside_vol_30d", "parkinson_30d", "parkinson_60d"):
    CATEGORY[_n] = "volatility"
for _n in ("volume_7d", "volume_30d", "quote_volume_7d", "quote_volume_30d", "amihud_30d", "amihud_60d"):
    CATEGORY[_n] = "liquidity"
for _n in ("funding_sum_1d", "funding_sum_3d", "funding_sum_7d", "funding_change", "funding_z_30d"):
    CATEGORY[_n] = "funding"

EXT_CATEGORY: Dict[str, str] = {
    "resid_ret_1d": "residual", "resid_ret_3d": "residual", "resid_ret_7d": "residual",
    "resid_ret_14d": "residual", "resid_ret_30d": "residual",
    "risk_ret_7d": "risk_adj", "risk_ret_14d": "risk_adj", "risk_ret_30d": "risk_adj",
    "vol_change_7_30": "vol_change", "vol_change_14_60": "vol_change",
    "down_up_30d": "tail", "tail_count_30d": "tail",
    "vol_ratio_7_30": "volume_ratio", "qv_ratio_7_30": "volume_ratio",
    "fund_ret_7d": "crowding", "age_days": "lifecycle",
}

DEFINITION: Dict[str, str] = {
    "ret_1d": "close_t / close_t-1 - 1", "ret_3d": "close_t / close_t-3 - 1",
    "ret_7d": "close_t / close_t-7 - 1", "ret_14d": "close_t / close_t-14 - 1",
    "ret_30d": "close_t / close_t-30 - 1",
    "vol_14d": "日收益 14 日标准差", "vol_30d": "日收益 30 日标准差",
    "downside_vol_30d": "负收益半方差开根（30D）",
    "parkinson_30d": "sqrt(mean(ln(H/L)^2) / (4·ln2))，30D",
    "parkinson_60d": "sqrt(mean(ln(H/L)^2) / (4·ln2))，60D",
    "volume_7d": "成交量 7 日均值", "volume_30d": "成交量 30 日均值",
    "quote_volume_7d": "成交额 7 日均值", "quote_volume_30d": "成交额 30 日均值",
    "amihud_30d": "mean(|ret| / quote_volume)，30D", "amihud_60d": "mean(|ret| / quote_volume)，60D",
    "funding_sum_1d": "当日 funding 汇总", "funding_sum_3d": "funding 3 日累计",
    "funding_sum_7d": "funding 7 日累计", "funding_change": "funding 日环比差分",
    "funding_z_30d": "funding 30 日横截面 z-score",
    "resid_ret_1d": "剔除 BTC beta 的残差收益 1 日累计",
    "resid_ret_3d": "同上 3 日", "resid_ret_7d": "同上 7 日",
    "resid_ret_14d": "同上 14 日", "resid_ret_30d": "同上 30 日",
    "risk_ret_7d": "ret_7d / vol_30d", "risk_ret_14d": "ret_14d / vol_30d",
    "risk_ret_30d": "ret_30d / vol_60d",
    "vol_change_7_30": "vol_7d / vol_30d", "vol_change_14_60": "vol_14d / vol_60d",
    "down_up_30d": "downside_vol_30d / upside_vol_30d",
    "tail_count_30d": "过去 30 日 |ret| > 20% 的天数",
    "vol_ratio_7_30": "volume_7d / volume_30d", "qv_ratio_7_30": "quote_volume_7d / quote_volume_30d",
    "fund_ret_7d": "funding_z_30d × ret_7d", "age_days": "上市至今天数（K 线首日替代 onboard_date）",
}

BASE_ORDER: List[str] = list(DIRECTION)
EXT_ORDER: List[str] = list(EXT_CATEGORY)


# ---------------------------------------------------------------- 基础统计量
def spearman(a: pd.Series, b: pd.Series) -> float:
    return float(a.rank().corr(b.rank()))


def daily_ic(score: pd.DataFrame, fwd: pd.DataFrame, uni_map: dict, dates: Sequence,
             pool_filter=None, min_samples: int = MIN_SAMPLES) -> pd.Series:
    """逐日横截面 Rank IC。pool_filter(t, pool) 可返回子池（分 universe 用）。"""
    rows = []
    for t in dates:
        month = str(t.to_period("M"))
        pool = sorted(uni_map.get(month, ()))
        if not pool or t not in score.index or t not in fwd.index:
            continue
        if pool_filter is not None:
            pool = pool_filter(t, pool)
        if len(pool) < min_samples:
            continue
        f = score.loc[t].reindex(pool).astype(float)
        r = fwd.loc[t].reindex(pool).astype(float)
        m = pd.concat([f, r], axis=1).dropna()
        if len(m) < min_samples:
            continue
        ic = spearman(m.iloc[:, 0], m.iloc[:, 1])
        if np.isfinite(ic):
            rows.append((t, ic))
    return pd.Series([v for _, v in rows], index=pd.DatetimeIndex([t for t, _ in rows]))


def icir(ic: pd.Series) -> float:
    if len(ic) == 0:
        return np.nan
    s = ic.std(ddof=1)
    return float(ic.mean() / s) if s > 0 else np.nan


def tstat(ic: pd.Series) -> float:
    if len(ic) == 0:
        return np.nan
    s = ic.std(ddof=1)
    return float(ic.mean() / s * np.sqrt(len(ic))) if s > 0 else np.nan


def newey_west_t(ic: pd.Series, max_lag: int = 5) -> float:
    """IC 序列自相关会高估 t 值，这里做 NW 校正（Bartlett 权重）。"""
    n = len(ic)
    if n < 3:
        return np.nan
    x = ic.values - ic.mean()
    var = float((x ** 2).sum())
    for lag in range(1, max_lag + 1):
        w = 1.0 - lag / (max_lag + 1.0)
        var += 2.0 * w * float((x[lag:] * x[:-lag]).sum())
    var /= n
    se = math.sqrt(var / n)
    return float(ic.mean() / se) if se > 0 else np.nan


def win_rate(ic: pd.Series) -> float:
    return float((ic > 0).mean()) if len(ic) else np.nan


def bh_qvalues(pvals: Dict[str, float]) -> Dict[str, float]:
    """Benjamini-Hochberg FDR，返回 q 值。"""
    names = list(pvals)
    ps = np.array([pvals[n] for n in names], dtype=float)
    m = len(ps)
    order = np.argsort(ps)
    q = np.empty(m)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        idx = order[i]
        prev = min(ps[idx] * m / (i + 1), prev)
        q[idx] = prev
    return {n: float(q[i]) for i, n in enumerate(names)}


def p_from_t(t: float) -> float:
    if not np.isfinite(t):
        return np.nan
    return float(math.erfc(abs(t) / math.sqrt(2.0)))


def max_drawdown(series: pd.Series) -> float:
    if len(series) == 0:
        return np.nan
    nav = (1.0 + series.fillna(0.0)).cumprod()
    return float((nav / nav.cummax() - 1.0).min())


# ---------------------------------------------------------------- 面板变换
def xs_zscore(df: pd.DataFrame) -> pd.DataFrame:
    mu = df.mean(axis=1)
    sd = df.std(axis=1, ddof=0).replace(0.0, np.nan)
    return df.sub(mu, axis=0).div(sd, axis=0).fillna(0.0)


def xs_neutralize(score: pd.DataFrame, controls: Dict[str, pd.DataFrame],
                  uni_map: dict, dates: Sequence) -> pd.DataFrame:
    """横截面 OLS 残差化：score ~ 1 + controls，返回残差宽表。"""
    out = pd.DataFrame(index=score.index, columns=score.columns, dtype=float)
    cnames = list(controls)
    for t in dates:
        pool = sorted(uni_map.get(str(t.to_period("M")), ()))
        if not pool or t not in score.index:
            continue
        y = score.loc[t].reindex(pool).astype(float)
        X = pd.DataFrame({"const": 1.0}, index=pool)
        for c in cnames:
            X[c] = controls[c].loc[t].reindex(pool).astype(float)
        m = pd.concat([y.rename("y"), X], axis=1).dropna()
        if len(m) < MIN_SAMPLES or m["y"].std(ddof=0) == 0:
            continue
        yv = m["y"].to_numpy(dtype=float)
        Xv = m[["const"] + cnames].to_numpy(dtype=float)
        beta, *_ = np.linalg.lstsq(Xv, yv, rcond=None)
        out.loc[t, m.index] = yv - Xv @ beta
    return out


def quintile_returns(score: pd.DataFrame, fwd: pd.DataFrame, uni_map: dict,
                     dates: Sequence, n_q: int = 5):
    """按横截面排序分 n_q 组，返回 ({q: 日均收益序列}, 多空序列)。"""
    buckets = {q: [] for q in range(n_q)}
    spread, sdates = [], []
    for t in dates:
        pool = sorted(uni_map.get(str(t.to_period("M")), ()))
        if not pool or t not in score.index or t not in fwd.index:
            continue
        f = score.loc[t].reindex(pool).astype(float)
        r = fwd.loc[t].reindex(pool).astype(float)
        m = pd.concat([f, r], axis=1).dropna()
        if len(m) < n_q * 2:
            continue
        groups = pd.qcut(m.iloc[:, 0].rank(method="first"), n_q, labels=False)
        means = m.iloc[:, 1].groupby(groups).mean()
        for q in range(n_q):
            buckets[q].append(means.get(q, np.nan))
        if 0 in means.index and (n_q - 1) in means.index:
            spread.append(means[n_q - 1] - means[0])
            sdates.append(t)
    q_series = {q: pd.Series(buckets[q]).dropna() for q in range(n_q)}
    return q_series, pd.Series(spread, index=pd.DatetimeIndex(sdates))


def rank_autocorr(score: pd.DataFrame, uni_map: dict, dates: Sequence) -> float:
    """因子排名的 1 日自相关。越高说明排名越稳、换手越低。"""
    vals = []
    for prev, t in zip(dates[:-1], dates[1:]):
        pool = sorted(uni_map.get(str(t.to_period("M")), ()))
        if not pool or t not in score.index or prev not in score.index:
            continue
        a = score.loc[prev].reindex(pool).astype(float)
        b = score.loc[t].reindex(pool).astype(float)
        m = pd.concat([a, b], axis=1).dropna()
        if len(m) < MIN_SAMPLES:
            continue
        c = spearman(m.iloc[:, 0], m.iloc[:, 1])
        if np.isfinite(c):
            vals.append(c)
    return float(np.mean(vals)) if vals else np.nan


# ---------------------------------------------------------------- 因子池
def _extension_factors(close: pd.DataFrame, base: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """16 个扩展因子（原 run_stage2e_extension 的逻辑，搬到库里）。"""
    kl = dl.load_klines()
    ret_1d = close.pct_change(fill_method=None)
    btc_ret = ret_1d[BTC]

    # 1. 残差收益：rolling 60D 市场模型（ret - β·ret_BTC）
    m_ret = ret_1d.rolling(60).mean()
    m_btc = btc_ret.rolling(60).mean()
    cov = ret_1d.sub(m_ret).mul(btc_ret.sub(m_btc), axis=0).rolling(60).mean()
    var = (btc_ret.sub(m_btc) ** 2).rolling(60).mean()
    beta = cov.div(var, axis=0)
    resid_1d = ret_1d - beta.mul(btc_ret, axis=0)

    vol_60d = ret_1d.rolling(60).std()
    vol_7d = ret_1d.rolling(7).std()

    ext: Dict[str, pd.DataFrame] = {}
    for n in (1, 3, 7, 14, 30):
        ext[f"resid_ret_{n}d"] = resid_1d.rolling(n).sum()

    ext["risk_ret_7d"] = (base["ret_7d"] / base["vol_30d"]).replace([np.inf, -np.inf], np.nan)
    ext["risk_ret_14d"] = (base["ret_14d"] / base["vol_30d"]).replace([np.inf, -np.inf], np.nan)
    ext["risk_ret_30d"] = (base["ret_30d"] / vol_60d).replace([np.inf, -np.inf], np.nan)

    ext["vol_change_7_30"] = (vol_7d / base["vol_30d"]).replace([np.inf, -np.inf], np.nan)
    ext["vol_change_14_60"] = (base["vol_14d"] / vol_60d).replace([np.inf, -np.inf], np.nan)

    pos_ret = ret_1d.where(ret_1d > 0, 0.0)
    upside_30d = (pos_ret ** 2).rolling(30).mean() ** 0.5
    ext["down_up_30d"] = (base["downside_vol_30d"] / upside_30d).replace([np.inf, -np.inf], np.nan)

    ext["tail_count_30d"] = (ret_1d.abs() > 0.20).astype(float).rolling(30).sum()

    ext["vol_ratio_7_30"] = (base["volume_7d"] / base["volume_30d"]).replace([np.inf, -np.inf], np.nan)
    ext["qv_ratio_7_30"] = (base["quote_volume_7d"] / base["quote_volume_30d"]).replace([np.inf, -np.inf], np.nan)

    ext["fund_ret_7d"] = base["funding_z_30d"].reindex_like(close) * base["ret_7d"]

    first_date = kl.groupby("symbol")["date"].min()
    age = (close.index.values[:, None] - first_date.reindex(close.columns).values[None, :]) / np.timedelta64(1, "D")
    ext["age_days"] = pd.DataFrame(age, index=close.index, columns=close.columns)

    return {k: ext[k] for k in EXT_ORDER}


def build_pool() -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """返回 (37 个因子原始宽表, close 宽表)。基础 21 + 扩展 16。"""
    base, close = fe.build_factor_library()
    pool = {n: base[n] for n in BASE_ORDER}
    pool.update(_extension_factors(close, base))
    return pool, close


def pool_table() -> pd.DataFrame:
    """因子定义表（报告 3.8.1 的机器可读版）。"""
    rows = []
    for name in BASE_ORDER + EXT_ORDER:
        group = "base" if name in DIRECTION else "extension"
        rows.append({
            "factor": name,
            "group": group,
            "category": CATEGORY.get(name) or EXT_CATEGORY.get(name, ""),
            "direction": DIRECTION.get(name, 0),
            "definition": DEFINITION.get(name, ""),
        })
    return pd.DataFrame(rows)


def forward_returns(close: pd.DataFrame, horizons: Iterable[int] = (1, 3, 7, 14)) -> Dict[int, pd.DataFrame]:
    return {k: close.shift(-k) / close - 1.0 for k in horizons}


def build_scores(pool: Dict[str, pd.DataFrame], fwd1: pd.DataFrame, uni_map: dict,
                 dates: Sequence) -> Tuple[Dict[str, pd.DataFrame], Dict[str, float], Dict[str, float]]:
    """方向对齐 + 横截面 z-score。

    返回 (scores, align_sign, ic_raw)。基础因子用经济先验方向；扩展因子用全样本 IC 符号。
    """
    scores, signs, ic_raw = {}, {}, {}
    for name, panel in pool.items():
        z = xs_zscore(panel)
        ic = daily_ic(z, fwd1, uni_map, dates)
        ic_raw[name] = float(ic.mean()) if len(ic) else np.nan
        prior = DIRECTION.get(name, 0)
        sign = prior if prior != 0 else (-1.0 if ic_raw[name] < 0 else 1.0)
        signs[name] = float(sign)
        scores[name] = z * sign
    return scores, signs, ic_raw


# ---------------------------------------------------------------- 复合因子
LAM = 0.5  # funding 惩罚强度（报告 3.5 口径）


def funding_cost_z(close: pd.DataFrame) -> pd.DataFrame:
    fund = dl.load_funding_daily()
    f1 = fund.pivot(index="date", columns="symbol", values="funding_sum_1d").sort_index()
    cost = f1.clip(lower=0.0).rolling(7).mean()
    return xs_zscore(cost.reindex(index=close.index, columns=close.columns).fillna(0.0))


def composite_scores(scores: Dict[str, pd.DataFrame], close: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """报告 3.5 的 6 个复合因子。"""
    lowvol, amihud = scores["parkinson_30d"], scores["amihud_60d"]
    fc = funding_cost_z(close)
    return {
        "C_lowvol": lowvol,
        "C_amihud": amihud,
        "C_lowvol+amihud": 0.5 * lowvol + 0.5 * amihud,
        "C_lowvol+funding": lowvol - LAM * fc,
        "C_amihud+funding": amihud - LAM * fc,
        "C_lowvol+amihud+funding": 0.5 * lowvol + 0.5 * amihud - LAM * fc,
    }


# ---------------------------------------------------------------- 子池
def pool_ex_big(t, pool):
    return [s for s in pool if s not in (BTC, ETH)]


def _tercile(t, pool, log_qv: pd.DataFrame, which: str):
    v = log_qv.loc[t].reindex(pool).dropna() if t in log_qv.index else pd.Series(dtype=float)
    if len(v) < 3:
        return []
    q1, q2 = v.quantile([1 / 3, 2 / 3])
    if which == "large":
        return list(v[v >= q2].index)
    if which == "small":
        return list(v[v <= q1].index)
    return list(v[(v > q1) & (v < q2)].index)


def universe_filters(log_qv: pd.DataFrame) -> Dict[str, callable]:
    return {
        "ex_btc_eth": pool_ex_big,
        "large": lambda t, p: _tercile(t, p, log_qv, "large"),
        "mid": lambda t, p: _tercile(t, p, log_qv, "mid"),
        "small": lambda t, p: _tercile(t, p, log_qv, "small"),
    }
