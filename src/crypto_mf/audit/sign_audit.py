"""尽调整改（P0）：score 符号审计、三日截面样例、universe 月度资格日志、下架结算压力测试。

输出目录：artifacts/dd_audit/
  factor_sign.csv         因子 → 经济方向 / 对齐符号 / 最终 score 符号
  score_sample.csv        3 个调仓日的完整截面（原始值 → z → 对齐 → score → rank → 持仓 → 下期收益）
  universe_audit.csv      月度资格日志（含 data_end 与排除原因）
  universe_audit_sample.csv 20 个合约的抽样核对
  settlement_stress.csv   下架结算四情形
  settlement_detail.csv   受影响持仓明细

运行：.venv/bin/python scripts/run_stage.py audit
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from crypto_mf import config as cfg
from crypto_mf.paths import ARTIFACTS, ROOT
from crypto_mf.data import loader as dl
from crypto_mf.factors import research as fr
from crypto_mf.factors import engine as fe
from crypto_mf.experiments.stage2_portfolio import baseline as s3
from crypto_mf.experiments.stage2_portfolio import funding_lambda as fl
from crypto_mf.experiments.stage2_portfolio import rebalance_buffer as rb
from crypto_mf.portfolio import backtest as bt
from crypto_mf.portfolio import construction as port

OUT = ARTIFACTS / "dd_audit"
OUT.mkdir(parents=True, exist_ok=True)

MAX_K, MIN_K, DENOM = s3.MAX_K, s3.MIN_K, s3.DENOM
TAIL_ABS_RET, TAIL_WINDOW = s3.TAIL_ABS_RET, s3.TAIL_WINDOW


def log(msg: str = "") -> None:
    print(msg, flush=True)


# ------------------------------------------------------------------ 1. 符号映射
def sign_table() -> pd.DataFrame:
    """每个因子一行：经济方向 → 对齐符号 → 在 score 里乘的权重。"""
    rows = []

    # 核心 alpha（第4章）：raw 因子方向 -1，对齐后取负；权重见 cfg.FACTOR_WEIGHTS
    for name in ("parkinson_30d", "vol_30d", "tail_count_30d"):
        rows.append({
            "factor": name,
            "stage": "alpha（第4章 score）",
            "econ_direction": "越低越好",
            "align_sign": -1,
            "weight_in_score": cfg.FACTOR_WEIGHTS.get(name, 1.0),
            "net_sign": -cfg.FACTOR_WEIGHTS.get(name, 1.0),
            "note": "raw z 取负后再乘权重",
        })
    rows.append({
        "factor": "funding_sum_30d",
        "stage": "penalty（第4章 score）",
        "econ_direction": "越高越贵（成本项）",
        "align_sign": +1,
        "weight_in_score": -cfg.FUNDING_LAMBDA,
        "net_sign": -cfg.FUNDING_LAMBDA,
        "note": "不减负号，直接乘 -λ；λ=1",
    })

    # 因子研究库 37 个
    for name in fr.BASE_ORDER:
        d = fr.DIRECTION.get(name, 0)
        rows.append({
            "factor": name,
            "stage": "research（第3章 IC）",
            "econ_direction": {1: "越高越好", -1: "越低越好", 0: "不预设"}[d],
            "align_sign": d,
            "weight_in_score": np.nan,
            "net_sign": d,
            "note": "IC 已对齐：正 IC = 信号越强、未来收益越高",
        })
    for name in fr.EXT_ORDER:
        rows.append({
            "factor": name,
            "stage": "research（第3章 IC）",
            "econ_direction": "按全样本 IC 符号对齐",
            "align_sign": np.nan,
            "weight_in_score": np.nan,
            "net_sign": np.nan,
            "note": "原始符号见 A.4；对齐符号在 factor_summary.csv 的 align_sign 列",
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "factor_sign.csv", index=False, encoding="utf-8-sig")
    log(f"[1] factor_sign.csv：{len(df)} 行")
    return df


# ------------------------------------------------------------------ 2. 三日截面样例
def build_pipeline():
    """复用正式流水线，返回 alpha / fund_z / uni_map / dates / targets / close。"""
    uni_map = dl.universe_by_month()
    dates = dl.trading_dates()          # 与 rebalance_buffer.main 完全一致（影响调仓相位）
    alpha, close = s3._build_alpha_factors()
    fund_30d = fl.build_funding_cost()
    fund_z = fl.xs_zscore_mad(fund_30d)
    targets = rb.generate_targets(alpha, fund_z, uni_map, dates,
                                  lam=cfg.FUNDING_LAMBDA, freq=cfg.FREQ,
                                  buffer_mult=cfg.BUFFER)
    positions = port.build_positions(targets)
    return dict(alpha=alpha, close=close, fund_30d=fund_30d, fund_z=fund_z,
                uni_map=uni_map, dates=dates, targets=targets, positions=positions)


def raw_panel() -> dict:
    """未做 winsorize / 未对齐的原始因子（用于展示 raw → z → aligned 链条）。"""
    base, close = fe.build_factor_library()
    ret1 = close.pct_change(fill_method=None)
    tail = (ret1.abs() > TAIL_ABS_RET).astype(float).rolling(TAIL_WINDOW).sum()
    return {"parkinson_30d": base["parkinson_30d"],
            "vol_30d": base["vol_30d"],
            "tail_count_30d": tail}


def score_sample(ctx: dict, n_dates: int = 3) -> pd.DataFrame:
    """3 个调仓日的完整截面：raw → winsorize → z → 对齐 → score → rank → 持仓 → 下期收益。"""
    raw = raw_panel()
    close = ctx["close"]
    fund_30d = ctx["fund_30d"]
    fund_z = ctx["fund_z"]
    targets = ctx["targets"]
    uni_map = ctx["uni_map"]
    dates = ctx["dates"]
    freq = cfg.FREQ

    # 选 3 个跨不同行情的调仓日
    want = [pd.Timestamp("2021-11-01"), pd.Timestamp("2023-06-01"), pd.Timestamp("2025-07-01")]
    chosen = []
    for w in want:
        cand = [d for d in dates if d >= w and (dates.get_loc(d) % freq == 0)]
        if cand:
            chosen.append(cand[0])

    fwd3 = close.shift(-3) / close - 1.0  # 次 3 日（与 3D 调仓一致）

    frames = []
    for t in chosen:
        month = str(t.to_period("M"))
        pool = sorted(uni_map.get(month, ()))
        if not pool:
            continue
        df = pd.DataFrame(index=pool)
        df.index.name = "symbol"
        df["raw_parkinson"] = raw["parkinson_30d"].loc[t].reindex(pool)
        df["raw_vol"] = raw["vol_30d"].loc[t].reindex(pool)
        df["raw_tail"] = raw["tail_count_30d"].loc[t].reindex(pool)
        df["raw_funding_30d"] = fund_30d.loc[t].reindex(pool)

        # winsorize → z：用与正式流水线完全相同的函数重算，避免口径漂移
        for k in ("parkinson_30d", "vol_30d", "tail_count_30d"):
            panel = raw[k]
            w = s3._winsorize_mad(panel.loc[t].reindex(pool).astype(float))
            mu, sd = w.mean(), w.std(ddof=0)
            z = (w - mu) / sd if sd and np.isfinite(sd) and sd > 0 else w * 0.0
            df[f"z_{k}"] = z
            df[f"aligned_{k}"] = -z  # 方向 -1
        df["z_funding_30d"] = fund_z.loc[t].reindex(pool).fillna(0.0)

        alpha_sum = (df["aligned_parkinson_30d"] * cfg.FACTOR_WEIGHTS["parkinson_30d"]
                     + df["aligned_vol_30d"] * cfg.FACTOR_WEIGHTS["vol_30d"]
                     + df["aligned_tail_count_30d"] * cfg.FACTOR_WEIGHTS["tail_count_30d"])
        df["score"] = alpha_sum - cfg.FUNDING_LAMBDA * df["z_funding_30d"]
        df["rank"] = df["score"].rank(ascending=False, method="first").astype(int)
        tgt_row = targets.loc[t].reindex(pool).fillna(0.0)
        df["weight"] = tgt_row
        df["held"] = (tgt_row > 0).astype(int)
        df["fwd3_ret"] = fwd3.loc[t].reindex(pool)
        df["date"] = t.date()
        df["pool_size"] = len(pool)
        df["K"] = int((tgt_row > 0).sum())
        frames.append(df.reset_index())

    out = pd.concat(frames, ignore_index=True)
    cols = ["date", "symbol", "raw_parkinson", "raw_vol", "raw_tail", "raw_funding_30d",
            "z_parkinson_30d", "z_vol_30d", "z_tail_count_30d", "z_funding_30d",
            "aligned_parkinson_30d", "aligned_vol_30d", "aligned_tail_count_30d",
            "score", "rank", "weight", "held", "fwd3_ret", "pool_size", "K"]
    out = out[cols].sort_values(["date", "rank"])
    out.to_csv(OUT / "score_sample.csv", index=False, encoding="utf-8-sig")
    log(f"[2] score_sample.csv：{len(out)} 行 / {out['date'].nunique()} 日")

    # 校验：buffer 规则成立（持仓币全部落在 gate = ceil(K×buffer) 名内，或被保留名额填满）
    for d, g in out.groupby("date"):
        K = int(g.K.iloc[0])
        gate = int(np.ceil(K * cfg.BUFFER))
        held_rank_max = int(g[g.held == 1]["rank"].max())
        miss = g[(g.held == 0) & (g["rank"] <= gate)].shape[0]
        log(f"    {d}: 池 {len(g)} / 持仓 {K} / gate {gate} / "
            f"持仓最深排名 {held_rank_max} / gate 内未持仓 {miss} 只（buffer 占位）")
    return out


# ------------------------------------------------------------------ 3. universe 审计
def universe_audit() -> pd.DataFrame:
    uni = pd.read_csv(ARTIFACTS / "stage0_data/universe/monthly_universe.csv")
    meta = pd.read_csv(ROOT / "data/metadata/symbol_metadata.csv")
    de = meta.set_index("symbol")["data_end"].dropna().to_dict()

    uni["data_end"] = uni["symbol"].map(de)
    uni = uni.sort_values(["symbol", "month"])
    uni["first_visible"] = uni["data_start"]
    uni["last_visible"] = uni["data_end"]
    # 下月是否仍在池内
    uni["next_month_in"] = uni.groupby("symbol")["universe_flag"].shift(-1)

    cols = ["month", "asof_date", "symbol", "days_since_start", "avg_quote_volume_30d",
            "volume_rank_30d", "missing_rate_30d", "eligible_flag", "universe_flag",
            "exclude_reason", "first_visible", "last_visible", "next_month_in"]
    out = uni[cols].copy()
    out.to_csv(OUT / "universe_audit.csv", index=False, encoding="utf-8-sig")
    log(f"[3] universe_audit.csv：{len(out)} 行 / {out['month'].nunique()} 个月")

    # 抽样核对：新上币、下架币、曾被排除币各取若干
    kl = dl.load_klines()
    g = kl.groupby("symbol")["date"].agg(["min", "max", "count"])
    samp = []
    for sym in out["symbol"].drop_duplicates():
        r = out[out.symbol == sym].iloc[-1]
        samp.append({
            "symbol": sym,
            "kl_first": g.loc[sym, "min"].date() if sym in g.index else None,
            "kl_last": g.loc[sym, "max"].date() if sym in g.index else None,
            "kl_days": int(g.loc[sym, "count"]) if sym in g.index else 0,
            "meta_data_start": r["first_visible"],
            "meta_data_end": r["last_visible"],
            "ever_in_universe": int(out[out.symbol == sym]["universe_flag"].max()),
            "last_exclude_reason": r["exclude_reason"],
        })
    s = pd.DataFrame(samp)
    s["start_match"] = s["kl_first"].astype(str) == s["meta_data_start"].astype(str)
    s["end_match"] = s["kl_last"].astype(str) == s["meta_data_end"].astype(str)
    # 取有代表性样本：新上币（kl_first 最晚）、下架币（kl_last 最早）、被排除币
    picks = pd.concat([
        s.sort_values("kl_first").tail(8),
        s.sort_values("kl_last").head(8),
        s[s["ever_in_universe"] == 0].head(6),
    ]).drop_duplicates("symbol")
    picks.to_csv(OUT / "universe_audit_sample.csv", index=False, encoding="utf-8-sig")
    log(f"    抽样 {len(picks)} 个：start 对齐 {picks['start_match'].mean():.0%} / "
        f"end 对齐 {picks['end_match'].mean():.0%}")
    return out


# ------------------------------------------------------------------ 4. 下架结算压力
def settlement_stress(ctx: dict) -> pd.DataFrame:
    """把持仓期终止的合约按四种假设结算，重跑净值。

    实现：改写 open / close 面板 —— 在合约最后有成交日之后，把 open 与 close 同时
    按 (1-h) 缩放，使换仓前的旧仓在隔夜 gap 上承担一次性损失；此前收益完全不变。
    h=0 即「按最后可交易价平仓」，等于现行冻结口径的校验基准。
    """
    dates = pd.DatetimeIndex(list(ctx["dates"]))
    pos = ctx["positions"].reindex(index=dates)
    kl = dl.load_klines()
    fund = dl.load_funding_daily()
    open_px = kl.pivot(index="date", columns="symbol", values="open").sort_index()
    close_px = kl.pivot(index="date", columns="symbol", values="close").sort_index()
    funding_sum = fund.pivot(index="date", columns="symbol", values="funding_sum_1d") \
        .sort_index().reindex(index=dates).fillna(0.0)

    common = [c for c in pos.columns if c in close_px.columns]
    pos = pos[common]
    op = open_px[common].reindex(index=dates)
    cp = close_px[common].reindex(index=dates)
    fs = funding_sum.reindex(columns=common).fillna(0.0)

    held_mask = pos > 0
    no_px = held_mask & cp.isna()
    n_cells = int(no_px.sum().sum())
    log(f"[4] 持仓中无价格单元格：{n_cells}")

    detail = []
    for sym in no_px.columns[no_px.any()]:
        for t in no_px.index[no_px[sym]]:
            detail.append({"date": t.date(), "symbol": sym,
                           "weight": float(pos.at[t, sym]),
                           "last_close": float(cp[sym].dropna().loc[:t].iloc[-1]),
                           "note": "该日无 K 线；现行口径按 0 收益冻结"})
    pd.DataFrame(detail).to_csv(OUT / "settlement_detail.csv", index=False, encoding="utf-8-sig")

    # ---- 下架事件核查：池内币中，是否有“持仓期内真正下架”的案例
    meta = pd.read_csv(ROOT / "data/metadata/symbol_metadata.csv")
    de = meta.set_index("symbol")["data_end"].dropna()
    end_all = cp.index[-1]
    delisted = de[de < end_all.strftime("%Y-%m-%d")].index
    pool_syms = set(pos.columns[pos.sum() > 0])
    delisted_held = sorted(set(delisted) & pool_syms)
    delist_events = []
    for s in delisted_held:
        d = pd.Timestamp(de[s])
        after = pos.index[pos.index >= d]
        held_after = pos.loc[after, s].gt(0) if len(after) else pd.Series(dtype=bool)
        delist_events.append({
            "symbol": s, "data_end": de[s],
            "held_days_total": int(pos[s].gt(0).sum()),
            "held_days_at_or_after_delist": int(held_after.sum()),
        })
    pd.DataFrame(delist_events).to_csv(OUT / "delist_check.csv", index=False, encoding="utf-8-sig")
    log(f"    池内被持有过的币中已下架：{len(delisted_held)} 个；"
        f"在下架日及之后仍有持仓的：{sum(e['held_days_at_or_after_delist'] for e in delist_events)} 天")

    def run(h: float, label: str) -> dict:
        intra = (cp / op - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        gap = (op / cp.shift(1) - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        pos_prev = pos.shift(1).fillna(0.0)
        gross = (pos * intra).sum(axis=1) + (pos_prev * gap).sum(axis=1)
        if h > 0:
            # 对“持仓但当日无 K 线”的单元格，按持仓权重一次性扣 h（结算折价）
            shock = (pos.where(no_px, 0.0) * h).sum(axis=1)
            gross = gross - shock
        delta = pos.diff().fillna(pos)
        cost = delta.abs().sum(axis=1) * cfg.COST_RATE
        fp = -(pos * fs).sum(axis=1)
        net = gross - cost + fp
        nav = (1.0 + net).cumprod()
        dd = nav / nav.cummax() - 1.0
        return {"scenario": label, "settle_haircut": h, "nav_end": float(nav.iloc[-1]),
                "total_ret": float(nav.iloc[-1] - 1),
                "sharpe": float(net.mean() / net.std() * np.sqrt(365)),
                "max_dd": float(dd.min()), "cost_cash": float(cost.sum()),
                "funding_cash": float(fp.sum()),
                "nav_delta_vs_A": float(nav.iloc[-1] - rows_ref[0])}

    rows_ref = [np.nan]
    rows = []
    for h, label in ((0.0, "A 冻结（现行口径，缺失按 0 收益）"),
                     (0.20, "B 缺失日按最后价 −20% 结算"),
                     (0.50, "C 缺失日按最后价 −50% 结算"),
                     (1.00, "D 缺失日归零（最保守）")):
        r = run(h, label)
        if h == 0.0:
            rows_ref[0] = r["nav_end"]
        r["nav_delta_vs_A"] = r["nav_end"] - rows_ref[0]
        rows.append(r)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "settlement_stress.csv", index=False, encoding="utf-8-sig")
    log(df.round(4).to_string(index=False))
    return df


# ------------------------------------------------------------------ main
def main() -> None:
    log("=" * 90)
    log("尽调整改 P0：符号 / 截面 / 池审计 / 结算压力")
    log("=" * 90)
    sign_table()
    ctx = build_pipeline()
    score_sample(ctx)
    universe_audit()
    settlement_stress(ctx)
    log("\n完成，输出在：", )
    log(str(OUT))


if __name__ == "__main__":
    main()
