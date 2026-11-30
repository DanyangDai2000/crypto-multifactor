"""实盘化改造 · 从「研究策略」改成「可交易模块」。

定位（与报告 7.7 的 No-Go 结论不冲突）：
    选币模型只负责「买哪些币」
    仓位模型负责「买多少」
    风控模型负责「什么时候不买」

三层结构
--------
1) 选币层（alpha 不变，只改工程约束）
   - 不可交易过滤：days_since_start > 180、avg_quote_volume_30d > 5000 万 U、
     missing_rate_30d = 0
   - funding 硬约束：funding_7d > 0.5% 禁止新开；funding_30d > 2% 权重减半
   - K = 6/8/10（默认 8），buffer 2.0，3D 调仓
   - 单币 cap 15%，BTC+ETH 合计 cap 25%（waterfall 分配）
   - 最小交易阈值 3%：目标与实际权重差 < 3% 不交易

2) 仓位层（现金仓位，而不是 beta 对冲）
   risk_on_score = min(趋势档, 宽度档)，崩盘过滤硬封顶 20%
   - 趋势档：mean(BTC > MA100, MA200, MA300)，全 1 → 1.0；混合 → 0.5；全 0 → 0.2
   - 宽度档：Top30 池内 20 日收益 > 0 的占比，>60% → 1.0；40~60% → 0.5；<40% → 0.2
   - 崩盘：BTC 7D < -15% 或 池内 70% 币 7D 下跌 → 0.2
   最终持仓 = 目标权重 × base_level × risk_on_score × dd_mult × vol_mult

3) 硬风控层
   - DD 阶梯：进入 -10/20/30%，退出 -5/15/25%（分级复位，避免长期不复位）
     仓位 1.0 / 0.7 / 0.4 / 0.2
   - 波动预算：min(1, 目标波动 / 近 30D 实现波动)，目标 25~35%

信号时点：全部用 t-1 收盘信息，t 日开盘成交，无前视。
收益口径：full（gap 归换仓前权重、intra 归换仓后权重），与阶段3/4 一致。

运行：
    PYTHONPATH=src .venv/bin/python -m crypto_mf.experiments.tradable
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from crypto_mf import config as cfg
from crypto_mf.data import loader as dl
from crypto_mf.paths import ARTIFACTS
from crypto_mf.portfolio import backtest as bt
from crypto_mf.experiments.stage2_portfolio import baseline as s3
from crypto_mf.experiments.stage2_portfolio import funding_lambda as fl

OOS_START = cfg.OOS_START
COST_RATE = bt.COST_RATE

# ---------------------------------------------------------------- 硬过滤阈值
MIN_AGE_DAYS = 180
MIN_ADV30 = 5e7               # 5000 万 USDT
MAX_MISSING_RATE = 0.0
FUND7_NEW_ENTRY_MAX = 0.005   # 0.5%
FUND30_HALVE = 0.02           # 2%
MIN_TRADE_DELTA = 0.03        # 3%

# ---------------------------------------------------------------- 仓位档位
TREND_LEVELS = (1.0, 0.5, 0.2)     # 强 / 中性 / risk-off
BREADTH_CUTS = (0.60, 0.40)
CRASH_BTC_7D = -0.15
CRASH_POOL_DOWN = 0.70
DD_LEVELS = (1.0, 0.7, 0.4, 0.2)   # lvl 0~3
DD_ENTER = (-0.10, -0.20, -0.30)
DD_EXIT = (-0.05, -0.15, -0.25)


# ================================================================ 数据准备
def build_inputs():
    """一次性构建 alpha、funding、池、可交易掩码、BTC 价格。"""
    uni_all = dl.load_universe()
    uni_map = dl.universe_by_month()
    dates = dl.trading_dates()

    alpha, close = s3._build_alpha_factors()
    fund30 = fl.build_funding_cost()
    fund_z = fl.xs_zscore_mad(fund30)

    fund = dl.load_funding_daily()
    f1d = fund.pivot(index="date", columns="symbol", values="funding_sum_1d").sort_index()
    fund7 = f1d.rolling(7).sum()

    # 月度可交易掩码（用月末构造的池信息，不引入前视）
    ok = uni_all[uni_all["universe_flag"] == 1].copy()
    ok["age_ok"] = ok["days_since_start"].fillna(0) >= MIN_AGE_DAYS
    ok["adv_ok"] = ok["avg_quote_volume_30d"].fillna(0) >= MIN_ADV30
    ok["miss_ok"] = ok["missing_rate_30d"].fillna(1.0) <= MAX_MISSING_RATE
    ok["tradeable"] = ok["age_ok"] & ok["adv_ok"] & ok["miss_ok"]
    trade_ok = {m: set(g.loc[g["tradeable"], "symbol"]) for m, g in ok.groupby("month")}
    diag = ok.groupby("month")[["age_ok", "adv_ok", "miss_ok", "tradeable"]].mean()

    return dict(uni_map=uni_map, dates=dates, alpha=alpha, close=close,
                fund30=fund30, fund_z=fund_z, fund7=fund7,
                trade_ok=trade_ok, filter_diag=diag, uni_all=uni_all)


# ================================================================ 选币层
def _cap_weights(w: pd.Series, cap: float | None, group_cap: float | None,
                 group: list[str]) -> pd.Series:
    """单币上限 + 分组上限，waterfall 再分配（不引入杠杆，总和保持 1）。"""
    if w.sum() <= 0:
        return w
    w = w / w.sum()

    if group_cap is not None and group:
        g = [s for s in group if s in w.index]
        gs = float(w[g].sum())
        if gs > group_cap:
            w[g] = w[g] * (group_cap / gs)
            w = w / w.sum()

    if cap is None:
        return w

    for _ in range(20):
        over = w > cap + 1e-12
        if not over.any():
            break
        excess = float((w[over] - cap).sum())
        w[over] = cap
        free = ~over
        if not free.any() or w[free].sum() <= 0:
            break
        base = w[free]
        room = (cap - base).clip(lower=0.0)
        if room.sum() <= 0:
            # 全部触顶：只能等权降到 cap 对应的可行解
            w = w / w.sum()
            break
        w[free] = base + excess * room / room.sum()
    return w / w.sum()


def build_targets(inp: dict, *, max_k: int = 8, buffer_mult: float = 2.0,
                  freq: int = 3, lam: float = 1.0,
                  weight_cap: float | None = 0.15,
                  group_cap: float | None = 0.25,
                  fund_filter: bool = True,
                  tradeable: bool = True,
                  min_delta: float | None = None) -> pd.DataFrame:
    """生成目标权重。所有判定只用 t 日收盘及之前的信息。"""
    uni_map, dates = inp["uni_map"], inp["dates"]
    alpha, fund_z = inp["alpha"], inp["fund_z"]
    fund7, fund30 = inp["fund7"], inp["fund30"]
    trade_ok = inp["trade_ok"]

    symbols = sorted({s for pool in uni_map.values() for s in pool})
    targets = pd.DataFrame(0.0, index=pd.DatetimeIndex(list(dates)), columns=symbols)

    cur: list[str] = []
    prev_row = pd.Series(0.0, index=symbols)

    for i, t in enumerate(dates):
        if i % freq != 0:
            targets.loc[t] = prev_row
            continue

        month = str(t.to_period("M"))
        pool = sorted(uni_map.get(month, ()))
        if not pool:
            targets.loc[t] = prev_row
            continue
        if tradeable:
            allowed = trade_ok.get(month, set())
            keep_pool = [s for s in pool if s in allowed]
            if len(keep_pool) >= 5:
                pool = keep_pool

        comp = None
        for name, panel in alpha.items():
            if t not in panel.index:
                continue
            row = panel.loc[t].reindex(pool).astype(float)
            wgt = cfg.FACTOR_WEIGHTS.get(name, 1.0)
            comp = row * wgt if comp is None else comp + row * wgt
        if comp is None:
            targets.loc[t] = prev_row
            continue

        if lam > 0 and t in fund_z.index:
            fz = fund_z.loc[t].reindex(pool).astype(float)
            comp = comp - lam * fz.fillna(0.0)

        comp = comp.replace([np.inf, -np.inf], np.nan).dropna()
        if comp.empty:
            targets.loc[t] = prev_row
            continue

        # funding 硬约束：新进名单排除 funding_7d 过高的币（已持有的不强制卖出）
        if fund_filter and t in fund7.index:
            f7 = fund7.loc[t].reindex(comp.index).astype(float)
            hot = set(f7[f7 > FUND7_NEW_ENTRY_MAX].index)
        else:
            hot = set()

        K_t = min(max_k, len(comp) // cfg.DENOM)
        if K_t < cfg.MIN_K:
            targets.loc[t] = prev_row
            continue

        ranked = comp.sort_values(ascending=False).index
        cur_set = set(cur)
        gate = int(np.ceil(K_t * buffer_mult))
        keep = [s for s in ranked[:gate] if s in cur_set][:K_t]
        keep_set = set(keep)
        fill = [s for s in ranked if s not in keep_set and s not in hot][: K_t - len(keep)]
        hold = keep + fill
        if not hold:
            targets.loc[t] = prev_row
            continue

        w = pd.Series(1.0 / len(hold), index=hold)

        # funding_30d > 2% 降权一半（剩余部分留作现金，不强行再分配）
        if fund_filter and t in fund30.index:
            f30 = fund30.loc[t].reindex(hold).astype(float)
            heavy = f30[f30 > FUND30_HALVE].index
            if len(heavy):
                w.loc[heavy] = w.loc[heavy] * 0.5

        w = _cap_weights(w, weight_cap, group_cap, ["BTCUSDT", "ETHUSDT"])

        row = pd.Series(0.0, index=symbols)
        row.loc[w.index] = w.values

        if min_delta is not None:
            # 只调整差额超过阈值的币，其余保持上一期权重
            diff = (row - prev_row).abs()
            keep_old = diff < min_delta
            row[keep_old] = prev_row[keep_old]
            if row.sum() > 0:
                row = row / row.sum()

        targets.loc[t] = row
        cur = list(w.index)
        prev_row = targets.loc[t]

    return targets


# ================================================================ 仓位层
def build_risk_score(inp: dict, *, base_level: float = 0.6,
                     use_trend: bool = True, use_breadth: bool = True,
                     use_crash: bool = True,
                     ma_windows: tuple = (100, 200, 300)) -> pd.DataFrame:
    """risk_on_score 及其分项（全部 shift(1)，t 日开盘可用）。"""
    dates = inp["dates"]
    close = inp["close"]
    uni_map = inp["uni_map"]

    btc = close["BTCUSDT"].reindex(dates)

    # A. BTC 多周期趋势分数
    flags = []
    for win in ma_windows:
        ma = btc.rolling(win).mean()
        flags.append((btc > ma) | ma.isna())
    trend_raw = sum(f.astype(float) for f in flags) / float(len(flags))
    trend_raw = trend_raw.shift(1).fillna(1.0)   # 预热期视为 risk-on，不强制减仓
    trend_lvl = np.where(trend_raw >= 0.999, TREND_LEVELS[0],
                         np.where(trend_raw <= 0.001, TREND_LEVELS[2], TREND_LEVELS[1]))

    # B. 市场宽度：池内 20 日收益 > 0 的占比
    ret20 = close / close.shift(20) - 1.0
    breadth = []
    for t in dates:
        pool = sorted(uni_map.get(str(t.to_period("M")), ()))
        if t not in ret20.index or not pool:
            breadth.append(np.nan)
            continue
        r = ret20.loc[t].reindex(pool).dropna()
        breadth.append(float((r > 0).mean()) if len(r) >= 10 else np.nan)
    breadth = pd.Series(breadth, index=dates).shift(1)
    breadth_lvl = np.where(breadth > BREADTH_CUTS[0], TREND_LEVELS[0],
                           np.where(breadth >= BREADTH_CUTS[1], TREND_LEVELS[1], TREND_LEVELS[2]))
    breadth_lvl = pd.Series(breadth_lvl, index=dates).fillna(TREND_LEVELS[0])

    # C. 崩盘过滤
    btc7 = btc / btc.shift(7) - 1.0
    down_share = []
    for t in dates:
        pool = sorted(uni_map.get(str(t.to_period("M")), ()))
        r7 = (close / close.shift(7) - 1.0)
        if t not in r7.index or not pool:
            down_share.append(np.nan)
            continue
        v = r7.loc[t].reindex(pool).dropna()
        down_share.append(float((v < 0).mean()) if len(v) >= 10 else np.nan)
    down_share = pd.Series(down_share, index=dates)
    crash = ((btc7.shift(1) < CRASH_BTC_7D) | (down_share.shift(1) > CRASH_POOL_DOWN)).fillna(False)

    parts = []
    if use_trend:
        parts.append(pd.Series(trend_lvl, index=dates))
    if use_breadth:
        parts.append(breadth_lvl)
    score = pd.concat(parts, axis=1).min(axis=1) if parts else pd.Series(1.0, index=dates)
    if use_crash:
        score = score.where(~crash, np.minimum(score, TREND_LEVELS[2]))

    out = pd.DataFrame({
        "trend_score": pd.Series(trend_raw, index=dates),
        "trend_level": pd.Series(trend_lvl, index=dates),
        "breadth": breadth,
        "breadth_level": breadth_lvl,
        "crash": crash,
        "risk_on": score,
        "base_level": base_level,
        "s_pos": score * base_level,
    }, index=dates)
    return out


def smooth_s(s: pd.Series, method: str = "ema", param: float = 15) -> pd.Series:
    """仓位序列平滑（因果，不引入前视）。

    实测结论（见 artifacts/tradable/smoothing*.csv）：
    - ema 最稳：span 3~20 的 Sharpe 跨度只有 0.05
    - step（每 N 天重估）不可用：7 个相位 Sharpe 0.71~1.25，纯相位运气
    - band（目标差 ≥δ 才动）在 base100 的三档设定下恒触发，等价于不平滑
    """
    if method == "none" or param is None or param <= 0:
        return s
    if method == "ema":
        return s.ewm(span=int(param), adjust=False).mean()
    if method == "confirm":
        out, cur = [], float(s.iloc[0])
        cand, cnt = None, 0
        for v in s.values:
            v = float(v)
            if abs(v - cur) < 1e-12:
                cand, cnt = None, 0
            else:
                if cand is not None and abs(v - cand) < 1e-12:
                    cnt += 1
                else:
                    cand, cnt = v, 1
                if cnt >= int(param):
                    cur, cand, cnt = v, None, 0
            out.append(cur)
        return pd.Series(out, index=s.index)
    raise ValueError(method)


def dd_multiplier(nav_series: np.ndarray, strict_reset: bool = False) -> np.ndarray:
    """组合回撤阶梯降仓，分级复位（施密特触发）。

    进入：-10% / -20% / -30%；退出：-5% / -15% / -25%（strict 时统一回到 -10%）。
    """
    out = np.ones(len(nav_series))
    peak = 1.0
    lvl = 0
    for i, nav in enumerate(nav_series):
        dd = nav / peak - 1.0
        if dd <= DD_ENTER[2]:
            lvl = 3
        elif dd <= DD_ENTER[1]:
            lvl = max(lvl, 2)
        elif dd <= DD_ENTER[0]:
            lvl = max(lvl, 1)

        if strict_reset:
            if dd > DD_ENTER[0]:
                lvl = 0
        else:
            if lvl == 3 and dd > DD_EXIT[2]:
                lvl = 2
            if lvl == 2 and dd > DD_EXIT[1]:
                lvl = 1
            if lvl == 1 and dd > DD_EXIT[0]:
                lvl = 0
        out[i] = DD_LEVELS[lvl]
        peak = max(peak, nav)
    return out


# ================================================================ 引擎
def run_engine(inp: dict, targets: pd.DataFrame, *, s_fixed: float | None = None,
               risk: pd.DataFrame | None = None, use_dd: bool = False,
               strict_dd: bool = False, vol_target: float | None = None,
               vol_floor: float = 0.0, lag: int = 1, cost_mult: float = 1.0,
               min_delta: float | None = None) -> dict:
    """逐日推进。lag=1 表示 t 日信号 t+1 开盘成交（默认）。"""
    dates = pd.DatetimeIndex(list(inp["dates"]))
    close = inp["close"].reindex(index=dates)
    cols = list(targets.columns)
    cl = close.reindex(columns=cols)

    tgt = targets.reindex(index=dates)[cols].fillna(0.0)
    op = inp["_open"][cols].reindex(index=dates)
    intra = (cl / op - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    gap = (op / cl.shift(1) - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    fund_m = inp["_fund"][cols].reindex(index=dates).fillna(0.0)

    pos = tgt.shift(lag).fillna(0.0)
    P, I, G, F = pos.values, intra.values, gap.values, fund_m.values

    n = len(dates)
    nav = 1.0
    nav_s = np.empty(n)
    gross_s, cost_s, fund_s, turn_s, expo_s = (np.zeros(n) for _ in range(5))
    ret_buf: list[float] = []
    prev_w = np.zeros(len(cols))
    peak = 1.0
    dd_state = 0
    lvl_s = np.zeros(n, dtype=int)

    if risk is not None:
        rp = risk.reindex(dates)["s_pos"].values
    else:
        rp = np.full(n, 1.0 if s_fixed is None else s_fixed)

    for t in range(n):
        s = rp[t]

        if use_dd:
            dd = nav / peak - 1.0
            if dd <= DD_ENTER[2]:
                dd_state = 3
            elif dd <= DD_ENTER[1]:
                dd_state = max(dd_state, 2)
            elif dd <= DD_ENTER[0]:
                dd_state = max(dd_state, 1)
            if strict_dd:
                if dd > DD_ENTER[0]:
                    dd_state = 0
            else:
                if dd_state == 3 and dd > DD_EXIT[2]:
                    dd_state = 2
                if dd_state == 2 and dd > DD_EXIT[1]:
                    dd_state = 1
                if dd_state == 1 and dd > DD_EXIT[0]:
                    dd_state = 0
            s = s * DD_LEVELS[dd_state]
        lvl_s[t] = dd_state

        if vol_target is not None and len(ret_buf) >= 30:
            sd = float(np.std(ret_buf[-30:], ddof=1)) * np.sqrt(365)
            if sd > 1e-12:
                s = min(s, max(vol_floor, min(1.0, vol_target / sd)))

        raw = P[t] * s
        if min_delta is not None:
            w = np.where(np.abs(raw - prev_w) >= min_delta, raw, prev_w)
        else:
            w = raw

        turn = float(np.abs(w - prev_w).sum())
        c = turn * COST_RATE * cost_mult
        g = float((prev_w * G[t]).sum() + (w * I[t]).sum())
        f = float(-(w * F[t]).sum())
        net = g - c + f
        nav_new = nav * (1.0 + net)

        nav_s[t] = nav_new
        gross_s[t], cost_s[t], fund_s[t], turn_s[t] = g, c, f, turn
        expo_s[t] = float(w.sum())

        prev_w = w
        nav = nav_new
        peak = max(peak, nav)
        ret_buf.append(net)

    prev_arr = np.concatenate([[1.0], nav_s[:-1]])
    return {
        "nav": pd.Series(nav_s, index=dates),
        "net_ret": pd.Series(nav_s / prev_arr - 1.0, index=dates),
        "gross_ret": pd.Series(gross_s, index=dates),
        "cost": pd.Series(cost_s, index=dates),
        "funding_pnl": pd.Series(fund_s, index=dates),
        "turnover": pd.Series(turn_s, index=dates),
        "exposure": pd.Series(expo_s, index=dates),
        "dd_level": pd.Series(lvl_s, index=dates),
    }


def metrics(res: dict, label: str, extra: dict | None = None) -> dict:
    nav, net = res["nav"], res["net_ret"]
    n = len(nav)
    years = n / 365.0
    dd = nav / nav.cummax() - 1.0
    sd = net.std()
    expo = res["exposure"]

    oos_m = nav.index >= pd.Timestamp(OOS_START)
    oos = nav[oos_m]
    base = float(nav[~oos_m].iloc[-1])
    oos_net = net[oos_m]
    oos_dd = oos / oos.cummax() - 1.0

    row = {
        "label": label,
        "nav_end": float(nav.iloc[-1]),
        "total_ret": float(nav.iloc[-1] - 1.0),
        "ann_ret": float(nav.iloc[-1] ** (1 / years) - 1.0),
        "ann_vol": float(sd * np.sqrt(365)),
        "sharpe": float(net.mean() / sd * np.sqrt(365)) if sd > 0 else np.nan,
        "max_dd": float(dd.min()),
        "calmar": float((nav.iloc[-1] ** (1 / years) - 1.0) / abs(dd.min())) if dd.min() < 0 else np.nan,
        "turnover_oneside": float(res["turnover"].mean() / 2.0),
        "total_cost": float(res["cost"].sum()),
        "total_funding": float(res["funding_pnl"].sum()),
        "avg_exposure": float(expo.mean()),
        "days_in_market": float((expo > 0.01).mean()),
        "oos_ret": float(oos.iloc[-1] / base - 1.0),
        "oos_dd": float(oos_dd.min()),
        "oos_sharpe": float(oos_net.mean() / oos_net.std() * np.sqrt(365)) if oos_net.std() > 0 else np.nan,
    }
    if extra:
        row.update(extra)
    return row


def yearly(res: dict) -> pd.DataFrame:
    nav, net = res["nav"], res["net_ret"]
    rows = []
    for y, idx in nav.groupby(nav.index.year).groups.items():
        seg = nav.loc[idx]
        prev = float(nav.shift(1).loc[idx[0]]) if idx[0] != nav.index[0] else 1.0
        sd = net.loc[idx].std()
        rows.append({
            "year": int(y),
            "ret": float(seg.iloc[-1] / prev - 1.0),
            "max_dd": float((seg / seg.cummax() - 1.0).min()),
            "sharpe": float(net.loc[idx].mean() / sd * np.sqrt(365)) if sd and sd > 0 else np.nan,
            "avg_exposure": float(res["exposure"].loc[idx].mean()),
        })
    return pd.DataFrame(rows)


def pool_ew_returns(inp: dict) -> pd.Series:
    """池内等权日收益（用于检验 risk_on 是否真有方向预测力）。"""
    close, uni_map, dates = inp["close"], inp["uni_map"], inp["dates"]
    ret = close.pct_change(fill_method=None)
    out = []
    for t in dates:
        pool = sorted(uni_map.get(str(t.to_period("M")), ()))
        if t not in ret.index or not pool:
            out.append(np.nan)
            continue
        r = ret.loc[t].reindex(pool).dropna()
        out.append(float(r.mean()) if len(r) >= 10 else np.nan)
    return pd.Series(out, index=dates)


# ================================================================ 主流程
def main():
    print("=" * 132)
    print("实盘化改造 · 选币 + 现金仓位 + 硬风控（long-only 防御型模块）")
    print("=" * 132)

    inp = build_inputs()
    dates = inp["dates"]
    print(f"[口径] 交易日 {dates[0].date()} ~ {dates[-1].date()}（{len(dates)} 天）")

    # 价格矩阵（引擎用）
    kl = dl.load_klines()
    inp["_open"] = kl.pivot(index="date", columns="symbol", values="open").sort_index()
    inp["_fund"] = (dl.load_funding_daily()
                    .pivot(index="date", columns="symbol", values="funding_sum_1d")
                    .sort_index().fillna(0.0))

    # ---------- 过滤诊断 ----------
    fd = inp["filter_diag"]
    print("\n[过滤诊断] 生效池内通过率（月均）")
    print(f"  上市 > {MIN_AGE_DAYS} 天      : {fd['age_ok'].mean():.1%}")
    print(f"  30D 日均成交 > 5000 万 U : {fd['adv_ok'].mean():.1%}")
    print(f"  30D 无缺 K               : {fd['miss_ok'].mean():.1%}")
    print(f"  三者同时通过             : {fd['tradeable'].mean():.1%}")

    # ---------- 选币层：默认参数 vs 原定型 ----------
    t_base = build_targets(inp, max_k=cfg.MAX_K, weight_cap=None, group_cap=None,
                           fund_filter=False, tradeable=False)
    res_base = run_engine(inp, t_base, s_fixed=1.0)
    print(f"\n[校验] 原定型复现（K10 / 满仓 / 无 cap / 无硬过滤）净值 "
          f"{res_base['nav'].iloc[-1]:.4f}（应为 2.9001）")

    rows, navs, keep_res = [], {}, {}

    def add(label, targets, **kw):
        res = run_engine(inp, targets, **kw)
        rows.append(metrics(res, label))
        navs[label] = res["nav"]
        keep_res[label] = res
        return res

    add("原定型 K10 满仓", t_base, s_fixed=1.0, cost_mult=1.0)

    # ---------- Phase 1：选币层工程改造 ----------
    t_p1 = build_targets(inp, max_k=8, weight_cap=0.15, group_cap=0.25)
    add("P1a 选币工程 K8 cap15 满仓", t_p1, s_fixed=1.0)
    add("P1a2 选币工程 K8 cap15 固定50%", t_p1, s_fixed=0.5)
    add("P1a3 选币工程 K6 cap15 满仓",
        build_targets(inp, max_k=6, weight_cap=0.15, group_cap=0.25), s_fixed=1.0)

    # ---------- Phase 2：现金仓位（单信号） ----------
    sig_defs = {
        "趋势": dict(use_trend=True, use_breadth=False, use_crash=False),
        "宽度": dict(use_trend=False, use_breadth=True, use_crash=False),
        "趋势+宽度": dict(use_trend=True, use_breadth=True, use_crash=False),
        "趋势+宽度+崩盘": dict(use_trend=True, use_breadth=True, use_crash=True),
    }
    risk_frames = {}
    for name, kw in sig_defs.items():
        risk_frames[name] = build_risk_score(inp, base_level=1.0, **kw)
        add(f"P2 {name}（base100）", t_p1, risk=risk_frames[name])
    for name, kw in sig_defs.items():
        rf = build_risk_score(inp, base_level=0.6, **kw)
        risk_frames[name + "@60"] = rf
        add(f"P2 {name}（base60）", t_p1, risk=rf)

    # ---------- 硬风控：DD 阶梯 + 波动预算 ----------
    rf60 = risk_frames["趋势+宽度+崩盘@60"]
    add("P2 趋势+宽度+崩盘 base60 +DD阶梯", t_p1, risk=rf60, use_dd=True)
    add("P2 趋势+宽度+崩盘 base60 +DD严格复位", t_p1, risk=rf60, use_dd=True, strict_dd=True)
    add("P2 趋势+宽度+崩盘 base60 +波动预算30%", t_p1, risk=rf60, vol_target=0.30, vol_floor=0.0)
    add("P2 完整（base60+DD+波动30%）", t_p1, risk=rf60, use_dd=True, vol_target=0.30)
    add("P2 完整（base60+DD+波动35%）", t_p1, risk=rf60, use_dd=True, vol_target=0.35)

    # ---------- 仓位平滑（推荐档：base100 + DD + 波动预算，EMA 平滑仓位序列） ----------
    rf100 = build_risk_score(inp, base_level=1.0, use_trend=True, use_breadth=True, use_crash=True)
    add("P2 base100+DD+vol30（未平滑）", t_p1, risk=rf100, use_dd=True, vol_target=0.30)
    for sp in (5, 10, 15):
        rfs = rf100.copy()
        rfs["s_pos"] = smooth_s(rf100["s_pos"], "ema", sp)
        add(f"P2 平滑版 base100 ema{sp}", t_p1, risk=rfs, use_dd=True, vol_target=0.30)

    # 固定仓位对照（证明不是择时，而是降杠杆）
    for lv in (0.6, 0.5, 0.3):
        add(f"对照 固定仓位 {lv:.0%}", t_p1, s_fixed=lv)

    # ---------- base_level 网格 ----------
    lvl_rows = []
    for b in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0):
        rf = build_risk_score(inp, base_level=b, use_trend=True, use_breadth=True, use_crash=True)
        r = run_engine(inp, t_p1, risk=rf, use_dd=True, vol_target=0.30)
        row = metrics(r, f"base{b:.0%}")
        row["base_level"] = b
        row["avg_risk_on"] = float(rf["risk_on"].mean())
        lvl_rows.append(row)
    df_lvl = pd.DataFrame(lvl_rows)

    # ---------- K / cap 网格 ----------
    kc_rows = []
    for k in (5, 6, 8, 10):
        for cap, gcap in ((None, None), (0.20, 0.25), (0.15, 0.25), (0.12, 0.22)):
            t = build_targets(inp, max_k=k, weight_cap=cap, group_cap=gcap)
            rf = build_risk_score(inp, base_level=0.6, use_trend=True, use_breadth=True, use_crash=True)
            r = run_engine(inp, t, risk=rf, use_dd=True, vol_target=0.30)
            row = metrics(r, f"K{k}_cap{cap}")
            row.update({"K": k, "cap": cap if cap is not None else np.nan,
                        "group_cap": gcap if gcap is not None else np.nan,
                        "avg_hold": float((t > 0).sum(axis=1).replace(0, np.nan).mean())})
            kc_rows.append(row)
    df_kc = pd.DataFrame(kc_rows)

    # ---------- 趋势参数邻域（区分「择时能力」与「参数运气」） ----------
    tr_rows, tr_only_rows = [], []
    for tag, wins in [("单 MA200", (200,)),
                      ("MA80/160/240", (80, 160, 240)),
                      ("MA100/200/300（基准）", (100, 200, 300)),
                      ("MA120/240/360", (120, 240, 360)),
                      ("MA150/300/450", (150, 300, 450))]:
        rf = build_risk_score(inp, base_level=0.6, use_trend=True, use_breadth=True,
                              use_crash=True, ma_windows=wins)
        r = run_engine(inp, t_p1, risk=rf, use_dd=True, vol_target=0.30)
        row = metrics(r, tag)
        row["avg_risk_on"] = float(rf["risk_on"].mean())
        tr_rows.append(row)

        # 只有趋势、不带宽度与崩盘：单独看趋势族自身是否稳
        rf2 = build_risk_score(inp, base_level=1.0, use_trend=True, use_breadth=False,
                               use_crash=False, ma_windows=wins)
        r2 = run_engine(inp, t_p1, risk=rf2)
        row2 = metrics(r2, tag)
        row2["avg_risk_on"] = float(rf2["risk_on"].mean())
        tr_only_rows.append(row2)
    df_tr = pd.DataFrame(tr_rows)
    df_tr_only = pd.DataFrame(tr_only_rows)

    # ---------- risk_on 的方向预测力 ----------
    ew = pool_ew_returns(inp)
    rf_full = risk_frames["趋势+宽度+崩盘@60"]
    fwd = ew.shift(-1)   # t 日信号 → t+1 日池收益（T+1 开盘建仓，近似）
    bands = [(0.0, 0.35, "risk-off（≤0.35）"), (0.35, 0.65, "中性（0.35~0.65）"),
             (0.65, 1.01, "risk-on（>0.65）")]
    band_rows = []
    for lo, hi, tag in bands:
        m = (rf_full["risk_on"] > lo) & (rf_full["risk_on"] <= hi)
        v = fwd[m].dropna()
        nxt = ew[m].dropna()
        band_rows.append({
            "band": tag, "days": int(m.sum()), "share": float(m.mean()),
            "fwd_pool_ew_mean": float(v.mean()) if len(v) else np.nan,
            "fwd_pool_ew_hit": float((v > 0).mean()) if len(v) else np.nan,
            "fwd_pool_ew_std": float(v.std()) if len(v) else np.nan,
        })
    df_band = pd.DataFrame(band_rows)
    hi_lo = (df_band.loc[df_band["band"].str.startswith("risk-on"), "fwd_pool_ew_mean"].iloc[0]
             - df_band.loc[df_band["band"].str.startswith("risk-off"), "fwd_pool_ew_mean"].iloc[0])

    # ---------- 择时增量：与同平均暴露的固定仓位比较 ----------
    p2_full = keep_res["P2 完整（base60+DD+波动30%）"]
    n_cmp = 0.0
    sig_rows = []
    for lab in ["对照 固定仓位 30%", "对照 固定仓位 60%"]:
        rr = keep_res[lab]
        diff = p2_full["net_ret"] - rr["net_ret"]
        # 按各自日均暴露的比值缩放到同一风险水平
        ratio = rr["exposure"].mean() / max(p2_full["exposure"].mean(), 1e-9)
        diff = p2_full["net_ret"] * ratio - rr["net_ret"]
        t = float(diff.mean() / diff.std() * np.sqrt(len(diff))) if diff.std() > 0 else np.nan
        sig_rows.append({"vs": lab, "mean_diff": float(diff.mean()), "t_stat": t})
    df_sig = pd.DataFrame(sig_rows)

    # ---------- 执行摩擦 ----------
    ex_rows = []
    for cm, lag, md, tag in [
        (1.0, 1, None, "基准（成本×1 / T+1 / 无阈值）"),
        (1.5, 1, None, "滑点×1.5（成本×1.5）"),
        (2.0, 1, None, "滑点×2（成本×2）"),
        (1.0, 2, None, "延迟一天成交（T+2）"),
        (1.0, 1, 0.03, "最小交易阈值 3%"),
        (1.5, 2, 0.03, "压力组合（×1.5 / T+2 / 3%）"),
    ]:
        tt = build_targets(inp, max_k=8, weight_cap=0.15, group_cap=0.25, min_delta=md)
        rf = build_risk_score(inp, base_level=0.6, use_trend=True, use_breadth=True, use_crash=True)
        r = run_engine(inp, tt, risk=rf, use_dd=True, vol_target=0.30,
                       cost_mult=cm, lag=lag, min_delta=md)
        row = metrics(r, tag)
        ex_rows.append(row)
    df_ex = pd.DataFrame(ex_rows)

    # ---------- 打印主表 ----------
    df = pd.DataFrame(rows)
    print("\n" + "=" * 132)
    print("主表（full 口径，扣成本 + funding；未投入部分为现金）")
    print("=" * 132)
    hdr = (f"  {'方案':<34s}{'净值':>8s}{'总收益':>10s}{'年化':>8s}{'波动':>8s}{'Sharpe':>7s}"
           f"{'回撤':>9s}{'Calmar':>7s}{'换手/日':>8s}{'成本':>7s}{'平均仓位':>9s}{'封存':>9s}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for r in rows:
        print(f"  {r['label']:<34s}{r['nav_end']:>8.3f}{r['total_ret']:>10.2%}{r['ann_ret']:>8.2%}"
              f"{r['ann_vol']:>8.2%}{r['sharpe']:>7.2f}{r['max_dd']:>9.2%}{r['calmar']:>7.2f}"
              f"{r['turnover_oneside']:>8.2%}{r['total_cost']:>7.2%}{r['avg_exposure']:>9.1%}"
              f"{r['oos_ret']:>9.2%}")

    # ---------- 判定 ----------
    d = {r["label"]: r for r in rows}
    print("\n" + "=" * 132)
    print("Phase 1 判据：回撤 30%~45% / 年化波动 25%~40% / Sharpe 不低于原策略太多")
    print("=" * 132)
    for lab in ["P1a 选币工程 K8 cap15 满仓", "P2 趋势+宽度+崩盘（base60）",
                "P2 完整（base60+DD+波动30%）"]:
        r = d[lab]
        dd_ok = -0.45 <= r["max_dd"] <= -0.30
        vol_ok = 0.25 <= r["ann_vol"] <= 0.40
        sh_ok = r["sharpe"] >= d["原定型 K10 满仓"]["sharpe"] - 0.20
        print(f"  {lab:<32s} 回撤 {r['max_dd']:>7.2%} {'✓' if dd_ok else '✗'}   "
              f"波动 {r['ann_vol']:>6.2%} {'✓' if vol_ok else '✗'}   "
              f"Sharpe {r['sharpe']:.2f} {'✓' if sh_ok else '✗'}   "
              f"封存 {r['oos_ret']:>7.2%}")

    print("\n[关键对照] 择时 vs 同水平固定仓位（Sharpe 差异 = 择时增量）")
    for a, b in [("P2 趋势+宽度+崩盘（base60）", "对照 固定仓位 60%"),
                 ("P2 完整（base60+DD+波动30%）", "对照 固定仓位 60%"),
                 ("P2 完整（base60+DD+波动30%）", "对照 固定仓位 30%")]:
        ra, rb = d[a], d[b]
        print(f"  {a:<34s} Sharpe {ra['sharpe']:.2f} / 回撤 {ra['max_dd']:>7.2%} / 仓位 {ra['avg_exposure']:.0%}"
              f"   vs {b:<18s} Sharpe {rb['sharpe']:.2f} / 回撤 {rb['max_dd']:>7.2%}"
              f"   ΔSharpe {ra['sharpe']-rb['sharpe']:+.2f}")

    print("\n" + "=" * 132)
    print("base_level 网格（K8/cap15 + 趋势+宽度+崩盘 + DD 阶梯 + 波动预算30%）")
    print("=" * 132)
    print(f"  {'base':>6s}{'平均risk_on':>12s}{'净值':>9s}{'年化':>8s}{'波动':>8s}{'Sharpe':>8s}"
          f"{'回撤':>9s}{'Calmar':>8s}{'平均仓位':>9s}{'封存':>9s}")
    for _, r in df_lvl.iterrows():
        print(f"  {r['base_level']:>6.0%}{r['avg_risk_on']:>12.2f}{r['nav_end']:>9.3f}{r['ann_ret']:>8.2%}"
              f"{r['ann_vol']:>8.2%}{r['sharpe']:>8.2f}{r['max_dd']:>9.2%}{r['calmar']:>8.2f}"
              f"{r['avg_exposure']:>9.1%}{r['oos_ret']:>9.2%}")

    print("\n" + "=" * 132)
    print("K × cap 网格（base60 + 全部风控）")
    print("=" * 132)
    print(f"  {'K':>3s}{'cap':>7s}{'组cap':>7s}{'平均持仓':>9s}{'净值':>9s}{'年化':>8s}{'波动':>8s}"
          f"{'Sharpe':>8s}{'回撤':>9s}{'换手/日':>8s}{'封存':>9s}")
    for _, r in df_kc.iterrows():
        cap_s = "none" if pd.isna(r["cap"]) else f"{r['cap']:.0%}"
        g_s = "none" if pd.isna(r["group_cap"]) else f"{r['group_cap']:.0%}"
        print(f"  {int(r['K']):>3d}{cap_s:>7s}{g_s:>7s}{r['avg_hold']:>9.2f}{r['nav_end']:>9.3f}"
              f"{r['ann_ret']:>8.2%}{r['ann_vol']:>8.2%}{r['sharpe']:>8.2f}{r['max_dd']:>9.2%}"
              f"{r['turnover_oneside']:>8.2%}{r['oos_ret']:>9.2%}")

    print("\n" + "=" * 132)
    print("趋势参数邻域（base60 + 宽度 + 崩盘 + DD 阶梯 + 波动预算30%；判据：Sharpe 跨度 ≤ 0.10 才算稳）")
    print("=" * 132)
    print(f"  {'均线组':<24s}{'平均risk_on':>12s}{'净值':>9s}{'波动':>8s}{'Sharpe':>8s}"
          f"{'回撤':>9s}{'封存':>9s}")
    for _, r in df_tr.iterrows():
        print(f"  {r['label']:<24s}{r['avg_risk_on']:>12.2f}{r['nav_end']:>9.3f}{r['ann_vol']:>8.2%}"
              f"{r['sharpe']:>8.2f}{r['max_dd']:>9.2%}{r['oos_ret']:>9.2%}")
    print(f"  → Sharpe 跨度 {df_tr['sharpe'].max() - df_tr['sharpe'].min():.3f}，"
          f"净值 {df_tr['nav_end'].min():.2f}~{df_tr['nav_end'].max():.2f}")

    print("\n" + "=" * 132)
    print("单趋势族邻域（只用 BTC 多周期趋势，不加宽度 / 崩盘）")
    print("=" * 132)
    print(f"  {'均线组':<24s}{'平均risk_on':>12s}{'净值':>9s}{'波动':>8s}{'Sharpe':>8s}"
          f"{'回撤':>9s}{'封存':>9s}")
    for _, r in df_tr_only.iterrows():
        print(f"  {r['label']:<24s}{r['avg_risk_on']:>12.2f}{r['nav_end']:>9.3f}{r['ann_vol']:>8.2%}"
              f"{r['sharpe']:>8.2f}{r['max_dd']:>9.2%}{r['oos_ret']:>9.2%}")
    print(f"  → Sharpe 跨度 {df_tr_only['sharpe'].max() - df_tr_only['sharpe'].min():.3f}，"
          f"净值 {df_tr_only['nav_end'].min():.2f}~{df_tr_only['nav_end'].max():.2f}")

    print("\n" + "=" * 132)
    print("方向预测力：risk_on 分档 → 次日池内等权收益（若信号有效，risk-on 档应显著更高）")
    print("=" * 132)
    print(f"  {'档位':<20s}{'天数':>7s}{'占比':>7s}{'次日池收益均值':>16s}{'上涨概率':>10s}{'日波动':>9s}")
    for _, r in df_band.iterrows():
        print(f"  {r['band']:<20s}{int(r['days']):>7d}{r['share']:>7.1%}"
              f"{r['fwd_pool_ew_mean']:>16.3%}{r['fwd_pool_ew_hit']:>10.1%}{r['fwd_pool_ew_std']:>9.2%}")
    print(f"  → risk-on 减 risk-off 的次日收益差 = {hi_lo:+.3%}/日"
          f"（年化约 {hi_lo*365:+.0%}，方向{'为正' if hi_lo > 0 else '为负'}）")

    print("\n[择时增量] 缩放到同风险水平后的日收益差（t>2 才算显著）")
    for _, r in df_sig.iterrows():
        print(f"  P2完整 vs {r['vs']:<16s} 日均差 {r['mean_diff']:+.5%}  t = {r['t_stat']:+.2f}")

    print("\n" + "=" * 132)
    print("执行摩擦敏感性（选 P2 完整配置）")
    print("=" * 132)
    print(f"  {'情形':<30s}{'净值':>9s}{'Sharpe':>8s}{'回撤':>9s}{'换手/日':>8s}{'成本':>8s}{'封存':>9s}")
    for _, r in df_ex.iterrows():
        print(f"  {r['label']:<30s}{r['nav_end']:>9.3f}{r['sharpe']:>8.2f}{r['max_dd']:>9.2%}"
              f"{r['turnover_oneside']:>8.2%}{r['total_cost']:>8.2%}{r['oos_ret']:>9.2%}")

    # ---------- 分年度 ----------
    print("\n" + "=" * 132)
    print("分年度：原定型 vs P1a vs P2 完整")
    print("=" * 132)
    for lab in ["原定型 K10 满仓", "P1a 选币工程 K8 cap15 满仓", "P2 完整（base60+DD+波动30%）"]:
        y = yearly(keep_res[lab])
        print(f"\n  【{lab}】")
        print(f"    {'年份':>6s}{'收益':>10s}{'回撤':>10s}{'Sharpe':>8s}{'平均仓位':>9s}")
        for _, rr in y.iterrows():
            print(f"    {int(rr['year']):>6d}{rr['ret']:>10.2%}{rr['max_dd']:>10.2%}"
                  f"{rr['sharpe']:>8.2f}{rr['avg_exposure']:>9.1%}")

    # ---------- 归档 ----------
    out = ARTIFACTS / "tradable"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "variants.csv", index=False)
    df_lvl.to_csv(out / "base_level.csv", index=False)
    df_kc.to_csv(out / "k_cap.csv", index=False)
    df_tr.to_csv(out / "trend_neighborhood.csv", index=False)
    df_tr_only.to_csv(out / "trend_only_neighborhood.csv", index=False)
    df_band.to_csv(out / "risk_on_predict.csv", index=False)
    df_sig.to_csv(out / "timing_increment.csv", index=False)
    df_ex.to_csv(out / "execution.csv", index=False)
    fd.reset_index().to_csv(out / "filter_diag.csv", index=False)
    pd.DataFrame(navs).to_csv(out / "nav.csv")
    keep_res["P2 完整（base60+DD+波动30%）"]["exposure"].to_csv(out / "exposure.csv")
    yearly(keep_res["P2 完整（base60+DD+波动30%）"]).to_csv(out / "yearly_p2full.csv", index=False)

    rf = risk_frames["趋势+宽度+崩盘@60"].copy()
    rf["dd_level"] = keep_res["P2 完整（base60+DD+波动30%）"]["dd_level"].reindex(rf.index).values
    rf["dd_mult"] = rf["dd_level"].map(lambda x: DD_LEVELS[int(x)])
    rf["s_total"] = keep_res["P2 完整（base60+DD+波动30%）"]["exposure"]
    rf.to_csv(out / "risk_score.csv")

    print(f"\n[归档] {out}/variants.csv · base_level.csv · k_cap.csv · execution.csv · "
          f"nav.csv · risk_score.csv · filter_diag.csv · yearly_p2full.csv")


if __name__ == "__main__":
    main()
