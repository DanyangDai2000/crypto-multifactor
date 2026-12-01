"""尽调整改（P1）：统计推断敏感性、funding 时点精确计提、订单级容量。

输出：artifacts/dd_audit/
  nw_lag.csv                     NW 滞后阶 5/10/21/63 对核心因子 t 值的影响
  bootstrap_block.csv            平稳 bootstrap 块长 10/21/42 对 95% 区间的影响
  overlapping_ic.csv             重叠（日频滚动）vs 非重叠（每 3 日取样）IC
  funding_precise.csv            8 小时（按 calc_time）精确计提 vs 日聚合
  funding_precise_nav.csv        两种口径下的净值差异（分段）
  capacity_orders.csv            订单级参与率（按真实换手）

运行：.venv/bin/python scripts/run_stage.py audit
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from crypto_mf import config as cfg
from crypto_mf.paths import ARTIFACTS, ROOT
from crypto_mf.data import loader as dl
from crypto_mf.factors import research as fr

OUT = ARTIFACTS / "dd_audit"
OUT.mkdir(parents=True, exist_ok=True)

CORE = ["parkinson_30d", "vol_30d", "tail_count_30d", "amihud_60d",
        "downside_vol_30d", "ret_1d", "age_days", "funding_sum_7d"]

SEGMENTS = [("2021", "2021-01-01", "2021-12-31"),
            ("2022", "2022-01-01", "2022-12-31"),
            (f"{cfg.OOS_START[:4]}-2026", cfg.OOS_START, "2026-10-31")]


def log(m: str = "") -> None:
    print(m, flush=True)


def load_ic() -> pd.DataFrame:
    return pd.read_csv(ARTIFACTS / "stage1_factor/factor_ic_timeseries.csv",
                       index_col=0, parse_dates=True)


# ------------------------------------------------------------------ 1. NW 滞后阶
def nw_lag_sensitivity() -> pd.DataFrame:
    ic = load_ic()
    rows = []
    for f in CORE:
        if f not in ic.columns:
            continue
        s = ic[f].dropna()
        base = {"factor": f, "n": len(s), "ic_mean": float(s.mean())}
        for lag in (5, 10, 21, 63):
            base[f"t_lag{lag}"] = fr.newey_west_t(s, max_lag=lag)
        base["t_naive"] = float(s.mean() / (s.std(ddof=1) / np.sqrt(len(s))))
        rows.append(base)
    df = pd.DataFrame(rows)
    df["t_range"] = df[[f"t_lag{l}" for l in (5, 10, 21, 63)]].max(axis=1) - \
                    df[[f"t_lag{l}" for l in (5, 10, 21, 63)]].min(axis=1)
    df.to_csv(OUT / "nw_lag.csv", index=False, encoding="utf-8-sig")
    log("[1] nw_lag.csv")
    log(df.round(3).to_string(index=False))
    return df


# ------------------------------------------------------------------ 2. bootstrap 块长
def stationary_bootstrap(x: np.ndarray, n_boot: int, block: int, seed: int = 7) -> np.ndarray:
    """Politis-Romano 平稳 bootstrap：几何块长，期望 block。"""
    rng = np.random.default_rng(seed)
    n = len(x)
    p = 1.0 / block
    out = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.empty(n, dtype=int)
        i = rng.integers(0, n)
        for k in range(n):
            idx[k] = i
            if rng.random() < p:
                i = rng.integers(0, n)
            else:
                i = (i + 1) % n
        out[b] = x[idx].mean()
    return out


def bootstrap_sensitivity(n_boot: int = 400) -> pd.DataFrame:
    ic = load_ic()
    rows = []
    for f in CORE:
        if f not in ic.columns:
            continue
        x = ic[f].dropna().values
        base = {"factor": f, "n": len(x), "ic_mean": float(x.mean())}
        for block in (10, 21, 42):
            sims = stationary_bootstrap(x, n_boot, block)
            base[f"lo_b{block}"] = float(np.percentile(sims, 2.5))
            base[f"hi_b{block}"] = float(np.percentile(sims, 97.5))
            base[f"neg_share_b{block}"] = float((sims < 0).mean())
        rows.append(base)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "bootstrap_block.csv", index=False, encoding="utf-8-sig")
    log("[2] bootstrap_block.csv")
    show = df[["factor", "ic_mean", "lo_b10", "hi_b10", "lo_b21", "hi_b21", "lo_b42", "hi_b42"]]
    log(show.round(4).to_string(index=False))
    return df


# ------------------------------------------------------------------ 3. 重叠 vs 非重叠
def overlapping_ic() -> pd.DataFrame:
    """3D / 7D / 14D 前瞻 IC：日频滚动重叠 vs 每 N 日取样非重叠。"""
    ic_path = ARTIFACTS / "stage1_factor/factor_decay.csv"
    dec = pd.read_csv(ic_path)
    rows = []
    from crypto_mf.factors import engine as fe
    base, close = fe.build_factor_library()
    uni_map = dl.universe_by_month()
    dates = dl.trading_dates()
    fwd = fr.forward_returns(close, horizons=(1, 3, 7, 14))

    panels = {
        "parkinson_30d": base["parkinson_30d"],
        "vol_30d": base["vol_30d"],
        "tail_count_30d": None,
        "amihud_60d": base["amihud_60d"],
    }
    ret1 = close.pct_change(fill_method=None)
    panels["tail_count_30d"] = (ret1.abs() > cfg.TAIL_ABS_RET).astype(float) \
        .rolling(cfg.TAIL_WINDOW).sum()

    for f, panel in panels.items():
        sign = fr.DIRECTION.get(f, -1)
        sc = panel * sign
        for h in (3, 7, 14):
            # 重叠
            ic_all = fr.daily_ic(sc, fwd[h], uni_map, dates)
            # 非重叠：只取 h 的整数倍日期
            sub = [d for d in dates if dates.get_loc(d) % h == 0]
            ic_non = fr.daily_ic(sc, fwd[h], uni_map, sub)
            rows.append({"factor": f, "horizon": f"{h}D",
                         "ic_overlap": float(ic_all.mean()), "n_overlap": len(ic_all),
                         "ic_nonoverlap": float(ic_non.mean()), "n_nonoverlap": len(ic_non),
                         "t_nonoverlap": fr.newey_west_t(ic_non, max_lag=h)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "overlapping_ic.csv", index=False, encoding="utf-8-sig")
    log("[3] overlapping_ic.csv")
    log(df.round(4).to_string(index=False))
    return df


# ------------------------------------------------------------------ 4. funding 精确计提
def funding_precise() -> pd.DataFrame:
    """按 calc_time 逐笔计提：00:00 UTC 结算归旧仓，其余归当日新仓。"""
    fr_raw = pd.read_csv(ROOT / "data/interim/funding_raw.csv",
                         usecols=["calc_time", "last_funding_rate", "symbol"])
    fr_raw["ts"] = pd.to_datetime(fr_raw["calc_time"], unit="ms")
    fr_raw["date"] = fr_raw["ts"].dt.normalize()
    fr_raw["hour"] = fr_raw["ts"].dt.hour
    fr_raw["is_open_settle"] = fr_raw["hour"] == 0

    pos = pd.read_csv(ARTIFACTS / "stage2_portfolio/trades/holdings_daily.csv",
                      index_col=0, parse_dates=True)
    # holdings_daily 是长表还是宽表？
    if {"date", "symbol"}.issubset(set(pos.reset_index().columns)):
        pos = pos.reset_index().pivot(index="date", columns="symbol", values="weight").fillna(0.0)
    dates = pos.index

    syms = [c for c in pos.columns if c in set(fr_raw["symbol"])]
    sub = fr_raw[fr_raw["symbol"].isin(syms)].copy()

    # 分两个桶：开盘前结算（hour==0）与盘中/盘后
    pre = sub[sub["is_open_settle"]].groupby(["date", "symbol"])["last_funding_rate"].sum()
    post = sub[~sub["is_open_settle"]].groupby(["date", "symbol"])["last_funding_rate"].sum()
    pre_m = pre.unstack("symbol").reindex(index=dates, columns=syms).fillna(0.0)
    post_m = post.unstack("symbol").reindex(index=dates, columns=syms).fillna(0.0)

    pos_prev = pos[syms].shift(1).fillna(0.0)
    pos_cur = pos[syms]
    f_precise = -(pos_prev * pre_m).sum(axis=1) - (pos_cur * post_m).sum(axis=1)

    daily = dl.load_funding_daily()
    d1 = daily.pivot(index="date", columns="symbol", values="funding_sum_1d") \
        .reindex(index=dates, columns=syms).fillna(0.0)
    f_daily = -(pos_cur * d1).sum(axis=1)

    df = pd.DataFrame({"funding_daily": f_daily, "funding_precise": f_precise})
    df["diff"] = df["funding_precise"] - df["funding_daily"]
    df.to_csv(OUT / "funding_precise_nav.csv", encoding="utf-8-sig")

    rows = []
    for name, a, b in SEGMENTS:
        d = df.loc[a:b]
        rows.append({"segment": name, "days": len(d),
                     "cum_daily": float(d["funding_daily"].sum()),
                     "cum_precise": float(d["funding_precise"].sum()),
                     "diff_pp": float(d["diff"].sum()) * 100,
                     "mean_abs_diff_bp": float(d["diff"].abs().mean()) * 1e4})
    full = df
    rows.append({"segment": "全样本", "days": len(full),
                 "cum_daily": float(full["funding_daily"].sum()),
                 "cum_precise": float(full["funding_precise"].sum()),
                 "diff_pp": float(full["diff"].sum()) * 100,
                 "mean_abs_diff_bp": float(full["diff"].abs().mean()) * 1e4})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "funding_precise.csv", index=False, encoding="utf-8-sig")
    log("[4] funding_precise.csv")
    log(out.round(4).to_string(index=False))
    return out


# ------------------------------------------------------------------ 5. 订单级容量
def capacity_orders() -> pd.DataFrame:
    pos = pd.read_csv(ARTIFACTS / "stage2_portfolio/trades/holdings_daily.csv",
                      index_col=0, parse_dates=True)
    if {"date", "symbol"}.issubset(set(pos.reset_index().columns)):
        pos = pos.reset_index().pivot(index="date", columns="symbol", values="weight").fillna(0.0)

    kl = dl.load_klines()
    qv = kl.pivot(index="date", columns="symbol", values="quote_volume").sort_index()
    qv = qv.reindex(index=pos.index, columns=pos.columns)

    delta = pos.diff()
    delta.iloc[0] = pos.iloc[0]
    rows = []
    n_dropped = 0
    for t in pos.index:
        d = delta.loc[t]
        traded = d[d.abs() > 1e-9]
        if traded.empty:
            continue
        for sym, dw in traded.items():
            adv = qv.at[t, sym]
            if not np.isfinite(adv) or adv <= 0:
                # 成交当日 quote_volume 缺失/为 0，算不出参与率：
                # 与交易账本的「成交笔数」相差的就是这一类，需在表里显式披露。
                n_dropped += 1
                continue
            rows.append({"date": t, "symbol": sym, "d_weight": float(dw),
                         "abs_d_weight": float(abs(dw)), "adv": float(adv)})
    tr = pd.DataFrame(rows)
    # 参与率 = |Δw| × AUM / ADV
    out_rows = []
    for aum in (1e6, 5e6, 10e6, 50e6):
        p = tr["abs_d_weight"] * aum / tr["adv"]
        out_rows.append({
            "aum_usd": aum, "n_orders": len(tr), "n_orders_total": len(tr) + n_dropped,
            "n_dropped": n_dropped,
            "part_p50": float(p.quantile(0.50)), "part_p90": float(p.quantile(0.90)),
            "part_p99": float(p.quantile(0.99)), "part_max": float(p.max()),
            "share_gt_1pct": float((p > 0.01).mean()),
            "share_gt_5pct": float((p > 0.05).mean()),
        })
    out = pd.DataFrame(out_rows)
    out.to_csv(OUT / "capacity_orders.csv", index=False, encoding="utf-8-sig")
    tr.to_csv(OUT / "orders_detail.csv", index=False, encoding="utf-8-sig")
    log("[5] capacity_orders.csv")
    log(out.round(5).to_string(index=False))
    return out


def main() -> None:
    log("=" * 90)
    log("尽调整改 P1：推断敏感性 / funding 时点 / 订单级容量")
    log("=" * 90)
    nw_lag_sensitivity()
    bootstrap_sensitivity()
    overlapping_ic()
    funding_precise()
    capacity_orders()
    log("\n完成：" + str(OUT))


if __name__ == "__main__":
    main()
