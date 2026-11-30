"""阶段2 改进实验 · beta 管理三层级（L1 名义对冲 / L2 beta 中性 / L3 纯多空）。

背景（报告 4.12）：
    阶段4 已证明封存期亏损来自 long-only 满仓的 beta 暴露，而不是 alpha 衰减。
    组合工程（buffer / 频率 / 成本 / funding 惩罚）只能优化 alpha 项与交易摩擦，
    无法改变 beta 暴露；风控层（阶段3）只能缩放总仓位。因此唯一待验证的问题是：
    剥离 beta 之后，alpha 是否仍然赚钱。

本脚本做三件事：
    1) 新增一个「可带负权重」的组合引擎，支持做空腿与对冲腿，其余口径与
       src/backtest.py 完全一致（t 收盘定信号 / t+1 开盘成交 / 换手双边 / funding 符号反转）；
    2) 在阶段2 定型配置（λ=1 / 3D / buffer=2.0）上叠加 L1 / L2 / L3；
    3) 两套收益口径并列跑：intraday（沿用现有口径 open→close）与 full（含隔夜，
       close→close 并对开盘换仓做分解），检验结论是否依赖口径。

判定标准（报告 4.12.1 预注册，不得事后改）：
    net Sharpe > 0.5 且封存期 net > 0  → alpha 可独立成立
    gross Sharpe > 0.8 但 net < 0      → alpha 存在但被成本吃掉
    gross Sharpe < 0.5                 → alpha 只存在于同池相对

运行：.venv/bin/python scripts/run_stage.py beta_management
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from crypto_mf.paths import ROOT as BASE, ARTIFACTS

from crypto_mf.data import loader as dl
from crypto_mf import config as cfg
from crypto_mf.experiments.stage2_portfolio import baseline as s3
from crypto_mf.experiments.stage2_portfolio import funding_lambda as fl
from crypto_mf.experiments.stage2_portfolio import sensitivity as s5

COST_RATE = cfg.COST_RATE             # 单边 0.09%
OOS_START = pd.Timestamp(cfg.OOS_START)
MAX_K = cfg.MAX_K
MIN_K = cfg.MIN_K
DENOM = cfg.DENOM
LAMBDA = cfg.FUNDING_LAMBDA
FREQ = cfg.FREQ
BUFFER = cfg.BUFFER
BTC = "BTCUSDT"
OUT = ARTIFACTS / "beta_management"


# ------------------------------------------------------------------ 价格与 funding
def load_px(dates: pd.DatetimeIndex):
    """返回 (open, close, funding_sum)，对齐到回测交易日。"""
    kl = dl.load_klines()
    open_px = kl.pivot(index="date", columns="symbol", values="open").sort_index().reindex(dates)
    close_px = kl.pivot(index="date", columns="symbol", values="close").sort_index().reindex(dates)
    fund = dl.load_funding_daily()
    funding = fund.pivot(index="date", columns="symbol", values="funding_sum_1d").sort_index().reindex(dates)
    return open_px, close_px, funding


# ------------------------------------------------------------------ 可做空的组合引擎
def run_engine(W: pd.DataFrame, dates: pd.DatetimeIndex, px, mode: str = "full",
               cost_rate: float = COST_RATE) -> dict:
    """对任意有符号权重矩阵 W 计算净值。

    W 为「t 日收盘确定的目标权重」，t+1 日开盘成交（与 portfolio.build_positions 同口径）。
    mode="full"    ：默认口径。open→close + 隔夜 gap（前一日持仓吃 close_{t-1}→open_t），
                     与 portfolio.backtest 的 full 口径完全一致，是真实 P&L。
    mode="intraday"：只计 open→close，仅用于执行分解附录（会系统性低估收益）。
    """
    open_px, close_px, funding = px
    cols = [c for c in W.columns if c in open_px.columns and c in close_px.columns]
    W = W.reindex(index=dates, columns=cols).fillna(0.0)
    pos = W.shift(1).fillna(0.0)

    intra = (close_px[cols] / open_px[cols] - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    gross = (pos * intra).sum(axis=1)

    if mode == "full":
        gap = (open_px[cols] / close_px[cols].shift(1) - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        gross = gross + (pos.shift(1).fillna(0.0) * gap).sum(axis=1)

    delta = pos - pos.shift(1).fillna(0.0)
    turnover = delta.abs().sum(axis=1)
    cost = turnover * cost_rate
    funding_pnl = -(pos * funding[cols].reindex(index=dates).fillna(0.0)).sum(axis=1)

    net = gross - cost + funding_pnl
    nav = (1.0 + net).cumprod()
    return {"nav": nav, "net": net, "gross": gross, "cost": cost,
            "turnover": turnover, "funding": funding_pnl, "pos": pos}


def _sharpe(r: pd.Series) -> float:
    sd = r.std()
    return float(r.mean() / sd * np.sqrt(365)) if sd and sd > 0 else np.nan


def _maxdd(nav: pd.Series) -> float:
    return float((nav / nav.cummax() - 1.0).min())


def stats(res: dict, dates: pd.DatetimeIndex) -> dict:
    nav, net, gross = res["nav"], res["net"], res["gross"]
    n = len(nav)
    years = n / 365.0
    oos = nav.index >= OOS_START
    oos_net = net[oos]
    base = float(nav[~oos].iloc[-1]) if (~oos).any() else 1.0
    return {
        "nav_end": float(nav.iloc[-1]),
        "total_ret": float(nav.iloc[-1] - 1.0),
        "ann_ret": float(nav.iloc[-1] ** (1.0 / years) - 1.0),
        "ann_vol": float(net.std() * np.sqrt(365)),
        "sharpe": _sharpe(net),
        "gross_sharpe": _sharpe(gross),
        "max_dd": _maxdd(nav),
        "turnover_oneside": float(res["turnover"].mean() / 2.0),
        "total_cost": float(res["cost"].sum()),
        "total_funding": float(res["funding"].sum()),
        "oos_ret": float(nav[oos].iloc[-1] / base - 1.0) if oos.any() else np.nan,
        "oos_sharpe": _sharpe(oos_net),
        "oos_maxdd": _maxdd(nav[oos] / base) if oos.any() else np.nan,
        "avg_gross": float(res["pos"].abs().sum(axis=1).mean()),
        "avg_net": float(res["pos"].sum(axis=1).mean()),
    }


# ------------------------------------------------------------------ 打分面板（一次算完，多次复用）
def score_panel(alpha: dict, fund_z: pd.DataFrame, uni_map: dict, dates: pd.DatetimeIndex,
                lam: float) -> dict:
    """逐日横截面综合分（已在池内），返回 {date: Series(降序)}。"""
    panel = {}
    for t in dates:
        pool = sorted(uni_map.get(str(t.to_period("M")), ()))
        if not pool:
            continue
        comp = None
        for name, p in alpha.items():
            if t not in p.index:
                continue
            row = p.loc[t].reindex(pool).astype(float)
            w = cfg.FACTOR_WEIGHTS.get(name, 1.0)
            comp = row * w if comp is None else comp + row * w
        if comp is None:
            continue
        if lam > 0 and fund_z is not None and t in fund_z.index:
            comp = comp - lam * fund_z.loc[t].reindex(pool).astype(float).fillna(0.0)
        comp = comp.replace([np.inf, -np.inf], np.nan).dropna()
        if comp.empty:
            continue
        panel[t] = comp.sort_values(ascending=False)
    return panel


# ------------------------------------------------------------------ 组合构建（支持双腿）
def generate_book(panel: dict, dates: pd.DatetimeIndex, freq: int = FREQ, buffer_mult: float = BUFFER,
                  k_long=None, k_short: int = 0, long_frac: float = 1.0,
                  short_frac: float = 0.0, vol_panel: pd.DataFrame = None,
                  weight_mode: str = "equal", score_cut: float = None) -> pd.DataFrame:
    """按 buffer 规则生成有符号目标权重。

    k_long=None  → K_t = min(MAX_K, M_t/DENOM)，K_t < MIN_K 时空仓
    score_cut    → 不给固定 K，改为「分数高于 cut 的币全拿」（按信号强度定宽度，K 随离散度浮动）
    weight_mode  → equal / inv_vol（逆波动率加权，需要 vol_panel）
    k_short>0    → 空头端取最差 K 只（分数最低），权重 -short_frac/K
    """
    syms = sorted({s for s in panel[next(iter(panel))].index} |
                  {s for v in panel.values() for s in v.index}) if panel else []
    if BTC not in syms:
        syms = sorted(set(syms) | {BTC})
    W = pd.DataFrame(0.0, index=pd.DatetimeIndex(list(dates)), columns=syms)

    cur_long: list = []
    cur_short: list = []
    prev = pd.Series(0.0, index=syms)

    for i, t in enumerate(dates):
        if i % freq != 0 or t not in panel:
            W.loc[t] = prev
            continue
        ranked = panel[t]
        M_t = len(ranked)
        if score_cut is not None:
            K = int(max(3, min(MAX_K, int((ranked >= score_cut).sum()))))
        else:
            K = min(MAX_K, M_t // DENOM) if k_long is None else int(k_long)
            if k_long is None and K < MIN_K:
                W.loc[t] = prev
                continue
            K = max(1, min(K, M_t))

        idx = list(ranked.index)
        asc = idx[::-1]                    # 分数最低（最差）在前

        # buffer：老持仓仍在前 K×buffer 名内就保留（多头看头部，空头看尾部）
        gate = int(np.ceil(K * buffer_mult))
        keep = [s for s in idx[:gate] if s in cur_long][:K]
        keep_set = set(keep)
        fill = [s for s in idx if s not in keep_set][: K - len(keep)]
        hold_long = keep + fill

        hold_short = []
        if k_short > 0 and len(asc) > k_short:
            gate_s = int(np.ceil(k_short * buffer_mult))
            keep_s = [s for s in asc[:gate_s] if s in cur_short][:k_short]
            keep_s_set = set(keep_s)
            fill_s = [s for s in asc if s not in keep_s_set][: k_short - len(keep_s)]
            hold_short = keep_s + fill_s

        row = pd.Series(0.0, index=syms)
        if not hold_long:
            W.loc[t] = prev
            continue
        if weight_mode == "inv_vol" and vol_panel is not None:
            v = vol_panel.loc[t].reindex(hold_long).astype(float) if t in vol_panel.index else pd.Series(np.nan, index=hold_long)
            iv = (1.0 / v).replace([np.inf, -np.inf], np.nan)
            if iv.notna().sum() >= max(1, len(hold_long) // 2) and iv.fillna(0).sum() > 0:
                iv = iv.fillna(iv.median())
                row[hold_long] = iv / iv.sum() * long_frac
            else:
                row[hold_long] = long_frac / len(hold_long)
        else:
            row[hold_long] = long_frac / len(hold_long)
        if hold_short:
            row[hold_short] = -short_frac / len(hold_short)
        W.loc[t] = row
        prev = row
        cur_long, cur_short = hold_long, hold_short

    return W


# ------------------------------------------------------------------ 对冲层
def rolling_beta(strategy_ret: pd.Series, btc_ret: pd.Series, window: int = 60,
                 upper: float = 1.5, smooth: int = 1) -> pd.Series:
    """滚动 beta（只用 t-1 及之前的信息），截断到 [0, upper]，可选平滑。"""
    cov = strategy_ret.rolling(window).cov(btc_ret)
    var = btc_ret.rolling(window).var()
    beta = (cov / var).clip(lower=0.0, upper=upper)
    if smooth > 1:
        beta = beta.rolling(smooth).mean()
    return beta.shift(1)


def apply_hedge(W: pd.DataFrame, h: pd.Series) -> pd.DataFrame:
    """在 BTC 上叠加空头：新权重 = 原权重 − h_t。"""
    W2 = W.copy()
    if BTC not in W2.columns:
        W2[BTC] = 0.0
    W2[BTC] = W2[BTC].sub(h.reindex(W2.index).fillna(0.0), axis=0)
    return W2


# ------------------------------------------------------------------ 判定
def verdict(st: dict) -> str:
    if st["sharpe"] > 0.5 and st["oos_ret"] > 0:
        return "A 独立成立"
    if st["gross_sharpe"] > 0.8 and st["sharpe"] < 0:
        return "B 有信号不可交易"
    if st["gross_sharpe"] < 0.5:
        return "C 只在同池相对"
    return "— 中间态"


def scale_gross(W: pd.DataFrame, gross_target: float) -> pd.DataFrame:
    """把总名义缩到 gross_target（只缩不放，保证不加杠杆）；缩放系数由当日目标权重直接决定，无前视。"""
    g = W.abs().sum(axis=1).replace(0.0, np.nan)
    k = (gross_target / g).clip(upper=1.0).fillna(0.0)
    return W.mul(k, axis=0)


def round2(panel: dict, dates: pd.DatetimeIndex, px, btc_close: pd.Series):
    """第二轮：参数邻域 / 对冲比例 / beta 窗口 / 无杠杆版本 / 分行情。"""
    btc_ret = btc_close.pct_change().fillna(0.0)

    def run(W, mode="full"):
        return stats(run_engine(W, dates, px, mode=mode), dates)

    # ---- S1：K 网格 × 是否 beta 对冲（full 口径，另附 intraday Sharpe 交叉验证）
    print()
    print("=" * 126)
    print("S1 · 持仓宽度 K × beta 对冲（λ=1 / 3D / buffer=2.0；L2 = 滚动 60D beta 空 BTC）")
    print("=" * 126)
    print(f"  {'K':>4s}{'无对冲仅Sharpe':>16s}{'对冲后Sharpe':>14s}{'无对冲封存':>12s}{'对冲后封存':>12s}"
          f"{'对冲后回撤':>12s}{'对冲后波动':>12s}{'平均空头':>10s}{'intraday Sharpe':>17s}")
    print("  " + "-" * 108)
    s1 = []
    for K in [4, 5, 6, 7, 8, 10, 15]:
        W = generate_book(panel, dates, k_long=K)
        r0 = run(W, "full")
        beta = rolling_beta(run_engine(W, dates, px, mode="full")["net"], btc_ret, 60, 1.5, 1)
        Wh = apply_hedge(W, beta)
        rh = run(Wh, "full")
        ri = run(Wh, "intraday")
        short_w = float((-Wh[BTC].where(Wh[BTC] < 0, 0.0)).mean())
        s1.append({"K": K, "sharpe_long": r0["sharpe"], "sharpe_hedged": rh["sharpe"],
                   "oos_long": r0["oos_ret"], "oos_hedged": rh["oos_ret"],
                   "dd_hedged": rh["max_dd"], "vol_hedged": rh["ann_vol"],
                   "avg_short": short_w, "sharpe_hedged_intraday": ri["sharpe"]})
        print(f"  {K:>4d}{r0['sharpe']:>16.2f}{rh['sharpe']:>14.2f}{r0['oos_ret']:>12.2%}"
              f"{rh['oos_ret']:>12.2%}{rh['max_dd']:>12.2%}{rh['ann_vol']:>12.2%}"
              f"{short_w:>10.2f}{ri['sharpe']:>17.2f}")

    # ---- S2：对冲比例 / beta 窗口（K=5）
    print()
    print("=" * 126)
    print("S2 · K=5 上的对冲参数邻域（full 口径）")
    print("=" * 126)
    W5 = generate_book(panel, dates, k_long=5)
    s2 = []
    print(f"  {'变体':<26s}{'净值':>8s}{'年化':>9s}{'波动':>8s}{'Sharpe':>8s}{'回撤':>9s}"
          f"{'封存期':>9s}{'封存Sharpe':>11s}{'换手/日':>9s}")
    print("  " + "-" * 96)

    def show(tag, W):
        st = run(W, "full")
        s2.append({"variant": tag, **st})
        print(f"  {tag:<26s}{st['nav_end']:>8.2f}{st['ann_ret']:>9.2%}{st['ann_vol']:>8.2%}"
              f"{st['sharpe']:>8.2f}{st['max_dd']:>9.2%}{st['oos_ret']:>9.2%}"
              f"{st['oos_sharpe']:>11.2f}{st['turnover_oneside']:>9.2%}")

    show("K5 无对冲", W5)
    for h in [0.25, 0.5, 0.75, 1.0]:
        show(f"K5 L1 h={h:.0%}", apply_hedge(W5, pd.Series(h, index=dates)))
    base5_net = run_engine(W5, dates, px, mode="full")["net"]
    for win in [30, 60, 90, 120]:
        b = rolling_beta(base5_net, btc_ret, win, 1.5, 1)
        show(f"K5 L2 β{win}D", apply_hedge(W5, b))
    b60 = rolling_beta(base5_net, btc_ret, 60, 1.5, 1)
    show("K5 L2 β60 MA20", apply_hedge(W5, rolling_beta(base5_net, btc_ret, 60, 1.5, 20)))

    # ---- S3：无杠杆版本（gross ≤ 1）
    print()
    print("=" * 126)
    print("S3 · 无杠杆版本：把总名义压到 gross=1.0（空头与多头同比例缩放，不需额外保证金）")
    print("=" * 126)
    s3rows = []
    for tag, W in [("K5 + L2 β60", apply_hedge(W5, b60)),
                   ("K5 + L1 h=50%", apply_hedge(W5, pd.Series(0.5, index=dates))),
                   ("K10 + L2 β60", apply_hedge(generate_book(panel, dates),
                                                rolling_beta(run_engine(generate_book(panel, dates),
                                                                        dates, px, "full")["net"],
                                                             btc_ret, 60, 1.5, 1)))]:
        for gt in [None, 1.0]:
            Ws = W if gt is None else scale_gross(W, gt)
            st = run(Ws, "full")
            tag2 = f"{tag} gross≤{gt}" if gt else f"{tag}（原始 gross）"
            s3rows.append({"variant": tag2, **st})
            print(f"  {tag2:<30s}净值 {st['nav_end']:>5.2f} / 年化 {st['ann_ret']:>7.2%} / "
                  f"波动 {st['ann_vol']:>6.2%} / Sharpe {st['sharpe']:.2f} / 回撤 {st['max_dd']:>7.2%} / "
                  f"封存期 {st['oos_ret']:>7.2%} / 毛暴露 {st['avg_gross']:.2f}")

    # ---- S4：分行情（4.12.2 要求 L3 必须重跑；候选方案一并给）
    print()
    print("=" * 126)
    print("S4 · 分行情（BTC 60 日累计 ±20% 切分，无重叠无前视）")
    print("=" * 126)
    lab = s5.regime_labels(btc_close, dates)
    labels = ["牛市", "熊市", "震荡"]
    books = {
        "LO K10（定型基准）": generate_book(panel, dates),
        "LO K5": W5,
        "K5 + L2 β60": apply_hedge(W5, b60),
        "K5 + L2 β60 gross≤1": scale_gross(apply_hedge(W5, b60), 1.0),
        "L3 多空 K10": generate_book(panel, dates, k_short=10, long_frac=0.5, short_frac=0.5),
    }
    btc_cum = {}
    s4 = []
    for name, W in books.items():
        res = run_engine(W, dates, px, mode="full")
        row = {"book": name}
        line = f"  {name:<24s}"
        for L in labels:
            m = (lab == L).values
            seg = res["net"][m]
            cum = float((1 + seg).prod() - 1)
            sharpe = _sharpe(seg)
            row[f"{L}_cum"] = cum
            row[f"{L}_sharpe"] = sharpe
            line += f"{L} {cum:>9.1%}/{sharpe:>5.2f}   "
        s4.append(row)
        print(line)
    for L in labels:
        m = (lab == L).values
        btc_cum[L] = float((1 + btc_ret[m]).prod() - 1)
    print("  BTC 同期            " + "".join(f"{L} {btc_cum[L]:>9.1%}/{'':>5s}   " for L in labels))
    print(f"  天数：" + "  ".join(f"{L} {int((lab == L).sum())} 天" for L in labels))

    # ---- S5：候选方案分年度
    print()
    print("=" * 126)
    print("S5 · 候选方案分年度（K5 + L2 β60，gross≤1.0）")
    print("=" * 126)
    Wc = scale_gross(apply_hedge(W5, b60), 1.0)
    resc = run_engine(Wc, dates, px, mode="full")
    nav, net = resc["nav"], resc["net"]
    s5rows = []
    print(f"  {'年份':>6s}{'收益':>10s}{'最大回撤':>10s}{'Sharpe':>8s}{'年化波动':>10s}")
    print("  " + "-" * 46)
    for y, idx in nav.groupby(nav.index.year).groups.items():
        seg = nav.loc[idx]
        prev = nav[nav.index < idx[0]]
        base = float(prev.iloc[-1]) if len(prev) else 1.0
        ret = float(seg.iloc[-1] / base - 1)
        dd = float((seg / seg.cummax() - 1).min())
        s5rows.append({"year": int(y), "ret": ret, "max_dd": dd,
                       "sharpe": _sharpe(net.loc[idx]), "vol": float(net.loc[idx].std() * np.sqrt(365))})
        print(f"  {int(y):>6d}{ret:>10.2%}{dd:>10.2%}{s5rows[-1]['sharpe']:>8.2f}{s5rows[-1]['vol']:>10.2%}")

    # ---- S5b：候选方案（gross 1.57，不缩放）分年度，用于对照
    print()
    print("=" * 126)
    print("S5b · 候选方案分年度（K5 + L2 β60，gross 1.57 未缩放）")
    print("=" * 126)
    r157 = run_engine(apply_hedge(W5, b60), dates, px, mode="full")
    nav157, net157 = r157["nav"], r157["net"]
    s5brows = []
    print(f"  {'年份':>6s}{'收益':>10s}{'最大回撤':>10s}{'Sharpe':>8s}{'年化波动':>10s}")
    print("  " + "-" * 46)
    for y, idx in nav157.groupby(nav157.index.year).groups.items():
        seg = nav157.loc[idx]
        prev = nav157[nav157.index < idx[0]]
        base = float(prev.iloc[-1]) if len(prev) else 1.0
        ret = float(seg.iloc[-1] / base - 1)
        dd = float((seg / seg.cummax() - 1).min())
        s5brows.append({"year": int(y), "ret": ret, "max_dd": dd,
                        "sharpe": _sharpe(net157.loc[idx]),
                        "vol": float(net157.loc[idx].std() * np.sqrt(365))})
        print(f"  {int(y):>6d}{ret:>10.2%}{dd:>10.2%}{s5brows[-1]['sharpe']:>8.2f}{s5brows[-1]['vol']:>10.2%}")
    for tag, mask in [("剔除 2021", net157.index.year != 2021),
                      ("剔除 2020 与 2021", ~net157.index.year.isin([2020, 2021]))]:
        print(f"  {tag}: Sharpe {_sharpe(net157[mask]):.3f}  累计 {float((1 + net157[mask]).prod() - 1):+.2%}")

    pd.DataFrame(s1).to_csv(OUT / "s1_k_grid.csv", index=False)
    pd.DataFrame(s2).to_csv(OUT / "s2_hedge_grid.csv", index=False)
    pd.DataFrame(s3rows).to_csv(OUT / "s3_no_leverage.csv", index=False)
    pd.DataFrame(s4).to_csv(OUT / "s4_regime.csv", index=False)
    pd.DataFrame(s5rows).to_csv(OUT / "s5_yearly.csv", index=False)
    pd.DataFrame(s5brows).to_csv(OUT / "s5b_yearly_gross157.csv", index=False)
    print()
    for f in ["s1_k_grid.csv", "s2_hedge_grid.csv", "s3_no_leverage.csv",
              "s4_regime.csv", "s5_yearly.csv",
              "s5b_yearly_gross157.csv"]:
        print(f"[归档] {OUT / f}")


def round3(panel: dict, dates: pd.DatetimeIndex, px, btc_close: pd.Series):
    """第三轮：持仓加权方式 / 按信号强度定宽度 / 候选方案成本拆解。"""
    btc_ret = btc_close.pct_change().fillna(0.0)
    vol_panel = px[1].pct_change(fill_method=None).rolling(30).std()

    def run(W, mode="full"):
        return stats(run_engine(W, dates, px, mode=mode), dates)

    def hedge60(W, mode="full"):
        b = rolling_beta(run_engine(W, dates, px, mode=mode)["net"], btc_ret, 60, 1.5, 1)
        return apply_hedge(W, b)

    # ---- S6：等权 vs 逆波动率加权（K=10 与动态 K）
    print()
    print("=" * 126)
    print("S6 · 持仓加权方式（等权 vs 逆波动率加权），full 口径")
    print("=" * 126)
    print(f"  {'组合':<34s}{'净值':>8s}{'年化':>9s}{'波动':>8s}{'Sharpe':>8s}{'回撤':>9s}"
          f"{'封存期':>9s}{'封存Sharpe':>11s}{'平均持仓数':>11s}")
    print("  " + "-" * 104)
    s6 = []
    cases = []
    for tag, kw in [("K10", dict(k_long=10)), ("K5", dict(k_long=5)),
                    ("动态 K", dict()), ("K10 + 逆波动率", dict(k_long=10, weight_mode="inv_vol")),
                    ("K5 + 逆波动率", dict(k_long=5, weight_mode="inv_vol")),
                    ("动态 K + 逆波动率", dict(weight_mode="inv_vol"))]:
        W = generate_book(panel, dates, vol_panel=vol_panel, **kw)
        cases.append((tag, W))
        Wh = hedge60(W)
        cases.append((tag + " + L2β60", Wh))
    for tag, W in cases:
        st = run(W)
        n_hold = float((W > 0).sum(axis=1).mean())
        s6.append({"book": tag, "avg_holdings": n_hold, **st})
        print(f"  {tag:<34s}{st['nav_end']:>8.2f}{st['ann_ret']:>9.2%}{st['ann_vol']:>8.2%}"
              f"{st['sharpe']:>8.2f}{st['max_dd']:>9.2%}{st['oos_ret']:>9.2%}"
              f"{st['oos_sharpe']:>11.2f}{n_hold:>11.2f}")

    # ---- S7：按信号强度定宽度（不预设 K）
    print()
    print("=" * 126)
    print("S7 · 不预设 K：只买综合分高于阈值的币（宽度随信号离散度浮动）+ L2 β60")
    print("=" * 126)
    print(f"  {'阈值':<20s}{'净值':>8s}{'年化':>9s}{'波动':>8s}{'Sharpe':>8s}{'回撤':>9s}"
          f"{'封存期':>9s}{'封存Sharpe':>11s}{'平均持仓':>10s}")
    print("  " + "-" * 92)
    s7 = []
    for cut in [0.5, 1.0, 1.5, 2.0, 2.5]:
        W = generate_book(panel, dates, score_cut=cut)
        Wh = hedge60(W)
        st = run(Wh)
        n_hold = float((W > 0).sum(axis=1).mean())
        s7.append({"score_cut": cut, "avg_holdings": n_hold, **st})
        print(f"  {'cut≥' + str(cut):<20s}{st['nav_end']:>8.2f}{st['ann_ret']:>9.2%}{st['ann_vol']:>8.2%}"
              f"{st['sharpe']:>8.2f}{st['max_dd']:>9.2%}{st['oos_ret']:>9.2%}"
              f"{st['oos_sharpe']:>11.2f}{n_hold:>10.2f}")

    # ---- S8：候选方案成本与口径交叉验证
    print()
    print("=" * 126)
    print("S8 · 候选方案拆解（K5 + L2β60；原始 gross 与 gross≤1 两个版本）")
    print("=" * 126)
    W5 = generate_book(panel, dates, k_long=5)
    cand = hedge60(W5)
    s8 = []
    for tag, W in [("K5+L2β60 (gross 1.57)", cand), ("K5+L2β60 (gross≤1)", scale_gross(cand, 1.0))]:
        for mode in ["full", "intraday"]:
            res = run_engine(W, dates, px, mode=mode)
            st = stats(res, dates)
            s8.append({"variant": tag, "mode": mode, **st})
            print(f"  {tag:<24s}{mode:<10s}净值 {st['nav_end']:>5.2f} / 年化 {st['ann_ret']:>7.2%} / "
                  f"Sharpe {st['sharpe']:.2f} / 回撤 {st['max_dd']:>7.2%} / 封存期 {st['oos_ret']:>7.2%} / "
                  f"换手 {st['turnover_oneside']:>5.2%}/日 / 成本 {st['total_cost']:>6.2%} / funding {st['total_funding']:>7.2%}")

    pd.DataFrame(s6).to_csv(OUT / "s6_weighting.csv", index=False)
    pd.DataFrame(s7).to_csv(OUT / "s7_width_rule.csv", index=False)
    pd.DataFrame(s8).to_csv(OUT / "s8_candidate.csv", index=False)
    print()
    for f in ["s6_weighting.csv", "s7_width_rule.csv", "s8_candidate.csv"]:
        print(f"[归档] {OUT / f}")


def decompose(W: pd.DataFrame, dates: pd.DatetimeIndex, px, mode: str = "full") -> pd.DataFrame:
    """把净收益拆成四块：多头腿价格、BTC 对冲腿价格、多头 funding、BTC 对冲 funding、成本。

    返回逐日分解（DataFrame），列：long_px / hedge_px / fund_long / fund_btc / cost / net。
    """
    open_px, close_px, funding = px
    cols = [c for c in W.columns if c in open_px.columns]
    W = W.reindex(index=dates, columns=cols).fillna(0.0)
    pos = W.shift(1).fillna(0.0)
    intra = (close_px[cols] / open_px[cols] - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    gap = (open_px[cols] / close_px[cols].shift(1) - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    long_cols = [c for c in cols if c != BTC]
    hedge_w = pos[BTC] if BTC in cols else pd.Series(0.0, index=dates)

    if mode == "full":
        long_px = (pos[long_cols] * intra[long_cols]).sum(axis=1) + \
                  (pos[long_cols].shift(1).fillna(0.0) * gap[long_cols]).sum(axis=1)
        hedge_px = hedge_w * intra[BTC] + hedge_w.shift(1).fillna(0.0) * gap[BTC]
    else:
        long_px = (pos[long_cols] * intra[long_cols]).sum(axis=1)
        hedge_px = hedge_w * intra[BTC]

    fund_btc = -(hedge_w * funding[BTC].reindex(index=dates).fillna(0.0))
    fund_long = -(pos[long_cols] * funding[long_cols].reindex(index=dates).fillna(0.0)).sum(axis=1)
    delta = pos - pos.shift(1).fillna(0.0)
    cost = delta.abs().sum(axis=1) * COST_RATE
    net = long_px + hedge_px + fund_long + fund_btc - cost
    return pd.DataFrame({"long_px": long_px, "hedge_px": hedge_px, "fund_long": fund_long,
                         "fund_btc": fund_btc, "cost": -cost, "net": net})


def round4(panel: dict, dates: pd.DatetimeIndex, px, btc_close: pd.Series):
    """第四轮：候选方案收益归因（多头腿 / 对冲腿 / funding carry / 成本），全样本与封存期。"""
    btc_ret = btc_close.pct_change().fillna(0.0)
    W5 = generate_book(panel, dates, k_long=5)
    b = rolling_beta(run_engine(W5, dates, px, mode="full")["net"], btc_ret, 60, 1.5, 1)
    cand = apply_hedge(W5, b)
    print()
    print("=" * 126)
    print("S9 · 候选方案收益归因：alpha 腿 / BTC 对冲腿 / funding carry / 成本（full 口径）")
    print("=" * 126)
    rows = []
    for tag, W in [("K5+L2β60 gross1.57", cand), ("K5+L2β60 gross≤1", scale_gross(cand, 1.0))]:
        d = decompose(W, dates, px, "full")
        for seg, m in [("全样本", pd.Series(True, index=dates)),
                       ("封存期", pd.Series(dates >= OOS_START, index=dates))]:
            comp = {}
            for c in ["long_px", "hedge_px", "fund_long", "fund_btc", "cost", "net"]:
                comp[c] = float(d.loc[m.values, c].sum())
            rows.append({"variant": tag, "segment": seg, **comp})
            print(f"  {tag:<22s}{seg:<6s} 多头腿 {comp['long_px']:>+8.2%} / 对冲腿 {comp['hedge_px']:>+8.2%} / "
                  f"多头funding {comp['fund_long']:>+7.2%} / 空头funding {comp['fund_btc']:>+8.2%} / "
                  f"成本 {comp['cost']:>+7.2%} / 合计 {comp['net']:>+8.2%}")
    print()
    print("  读法：若「合计」主要由 hedge_px 与 fund_btc 贡献，则赚的是对冲腿的 carry，而不是横截面 alpha。")
    pd.DataFrame(rows).to_csv(OUT / "s9_attribution.csv", index=False)
    print(f"[归档] {OUT / 's9_attribution.csv'}")


def main():
    print("=" * 126)
    print("阶段2 改进实验 · beta 管理（L1 名义对冲 / L2 beta 中性 / L3 纯多空）")
    print(f"配置：λ={LAMBDA} / {FREQ}D / buffer={BUFFER} / 成本单边 {COST_RATE:.2%} / 封存期自 {cfg.OOS_START}")
    print("=" * 126)

    dates = dl.trading_dates()
    uni_map = dl.universe_by_month()
    px = load_px(dates)
    alpha, _ = s3._build_alpha_factors()
    fund_z = fl.xs_zscore_mad(fl.build_funding_cost())
    panel = score_panel(alpha, fund_z, uni_map, dates, LAMBDA)
    print(f"[口径] 交易日 {dates[0].date()} ~ {dates[-1].date()}（{len(dates)} 天）；"
          f"有分数日 {len(panel)} 天")

    btc_close = px[1][BTC]
    btc_intra = (px[1][BTC] / px[0][BTC] - 1.0).fillna(0.0)

    runs = []   # (label, W, note)
    # ---- 基准：long-only K=10 / K=5
    W_k10 = generate_book(panel, dates)
    W_k5 = generate_book(panel, dates, k_long=5)
    runs.append(("LO K10（定型基准）", W_k10))
    runs.append(("LO K5", W_k5))

    # ---- L3 纯多空：Q5 多 50% + Q1 空 50%
    W_ls10 = generate_book(panel, dates, k_short=10, long_frac=0.5, short_frac=0.5)
    W_ls5 = generate_book(panel, dates, k_long=5, k_short=5, long_frac=0.5, short_frac=0.5)
    runs.append(("L3 多空 K10 (50/50)", W_ls10))
    runs.append(("L3 多空 K5 (50/50)", W_ls5))

    for mode in ["intraday", "full"]:
        btc_ret = btc_intra if mode == "intraday" else btc_close.pct_change().fillna(0.0)

        # 未对冲基准（用于估 beta）
        base_res = run_engine(W_k10, dates, px, mode=mode)
        beta = rolling_beta(base_res["net"], btc_ret, window=60, upper=1.5, smooth=1)
        beta_s = rolling_beta(base_res["net"], btc_ret, window=60, upper=1.5, smooth=20)

        rows = []
        for label, W in runs:
            res = run_engine(W, dates, px, mode=mode)
            st = stats(res, dates)
            rows.append({"mode": mode, "book": label, "hedge": "none", **st})

        # L1 名义对冲
        for h in [0.25, 0.5, 0.75, 1.0]:
            res = run_engine(apply_hedge(W_k10, pd.Series(h, index=dates)), dates, px, mode=mode)
            rows.append({"mode": mode, "book": "LO K10", "hedge": f"L1 h={h:.0%}", **stats(res, dates)})
        # L2 beta 中性
        for tag, b in [("L2 β60", beta), ("L2 β60 MA20", beta_s)]:
            res = run_engine(apply_hedge(W_k10, b), dates, px, mode=mode)
            rows.append({"mode": mode, "book": "LO K10", "hedge": tag, **stats(res, dates)})
        # L1 叠在 K5 上
        for h in [0.5, 1.0]:
            res = run_engine(apply_hedge(W_k5, pd.Series(h, index=dates)), dates, px, mode=mode)
            rows.append({"mode": mode, "book": "LO K5", "hedge": f"L1 h={h:.0%}", **stats(res, dates)})
        # L2 叠在 K5 上
        b5 = rolling_beta(run_engine(W_k5, dates, px, mode=mode)["net"], btc_ret, 60, 1.5, 1)
        res = run_engine(apply_hedge(W_k5, b5), dates, px, mode=mode)
        rows.append({"mode": mode, "book": "LO K5", "hedge": "L2 β60", **stats(res, dates)})

        df = pd.DataFrame(rows)
        df["verdict"] = df.apply(verdict, axis=1)
        df.to_csv(OUT / f"beta_mgmt_{mode}.csv", index=False)

        print()
        print("=" * 126)
        print(f"收益口径 = {mode}"
              + ("（open→close，与历史报告一致）" if mode == "intraday"
                 else "（含隔夜 gap，更接近真实持仓 P&L）"))
        print("=" * 126)
        hdr = (f"  {'组合':<22s}{'对冲':<14s}{'净值':>8s}{'年化':>9s}{'波动':>8s}{'Sharpe':>8s}"
               f"{'毛Sharpe':>9s}{'回撤':>9s}{'封存期':>9s}{'封存Sharpe':>11s}{'毛暴露':>8s}{'净暴露':>8s}")
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))
        for _, r in df.iterrows():
            print(f"  {r['book']:<22s}{r['hedge']:<14s}{r['nav_end']:>8.2f}{r['ann_ret']:>9.2%}"
                  f"{r['ann_vol']:>8.2%}{r['sharpe']:>8.2f}{r['gross_sharpe']:>9.2f}"
                  f"{r['max_dd']:>9.2%}{r['oos_ret']:>9.2%}{r['oos_sharpe']:>11.2f}"
                  f"{r['avg_gross']:>8.2f}{r['avg_net']:>8.2f}")
        print()
        print("  判定（报告 4.12.1 预注册）：")
        for _, r in df.iterrows():
            if r["hedge"] != "none":
                print(f"    {r['book']:<18s}{r['hedge']:<14s}→ {r['verdict']}")
        print(f"  BTC 同期：", end="")
        if mode == "intraday":
            print(f"open→close 累计 {float((1 + btc_intra).prod() - 1):.2%}")
        else:
            print(f"close→close 累计 {float(btc_close.iloc[-1] / btc_close.iloc[0] - 1):.2%}")

    print()
    print(f"[归档] {OUT / 'beta_mgmt_intraday.csv'}")
    print(f"[归档] {OUT / 'beta_mgmt_full.csv'}")

    round2(panel, dates, px, btc_close)
    round3(panel, dates, px, btc_close)
    round4(panel, dates, px, btc_close)


if __name__ == "__main__":
    main()
