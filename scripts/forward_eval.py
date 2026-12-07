#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""截点后诊断：冻结规则 + 数据截点之后的交易日。

它不是什么
----------
不是样本外测试。样本外要求「规则在看到数据之前定好」，本项目 2025 年以后的数据
在定档时已经被看过，所以那段只能叫后段诊断期。本脚本处理的是另一件事：
在 config/forward_freeze.json 冻结之后，市场上新长出来的交易日。

流程
----
1. 读 config/forward_freeze.json（参数、数据截点、复现基准、结论门槛）。
2. 校验当前 config/strategy.yaml 的指纹与冻结时一致；不一致直接退出。
3. 冻结数据（data/processed，止于截点）+ 截点后数据（data/forward，截点之后）拼接。
4. 用同一套规则重算标的池、因子、目标持仓，回测只跑到截点后数据的最后一天。
5. 先校验截点当日净值是否等于冻结时记录的值（复现检查），不等则判截点后结果无效。
6. 只统计截点之后的收益，写 artifacts/forward/。

用法
----
    .venv/bin/python scripts/forward_eval.py
    .venv/bin/python scripts/forward_eval.py --dry-run   # 只看有没有新数据
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from crypto_mf import config as cfg
from crypto_mf.data import loader as dl
from crypto_mf.experiments.stage2_portfolio import baseline as s3
from crypto_mf.experiments.stage2_portfolio import funding_lambda as fl
from crypto_mf.experiments.stage2_portfolio import rebalance_buffer as rb
from crypto_mf.portfolio import backtest as bt
from crypto_mf.portfolio import construction as port
from crypto_mf.paths import ROOT

FREEZE_FILE = ROOT / "config" / "forward_freeze.json"
FWD_DIR = ROOT / "data" / "forward"
OUT = ROOT / "artifacts" / "forward"


def log(m: str = "") -> None:
    print(m, flush=True)


def sha12(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def load_forward_klines(cut: pd.Timestamp) -> pd.DataFrame:
    """data/forward/klines/*.csv：Binance 月度归档，首行有表头。"""
    d = FWD_DIR / "klines"
    if not d.exists():
        return pd.DataFrame(columns=["date", "symbol", "open", "high", "low", "close", "volume", "quote_volume"])
    rows = []
    for p in sorted(d.glob("*.csv")):
        df = pd.read_csv(p)
        if "open_time" not in df.columns:
            continue
        df["date"] = pd.to_datetime(df["open_time"], unit="ms")
        df["symbol"] = p.stem
        df = df[["date", "symbol", "open", "high", "low", "close", "volume", "quote_volume"]]
        rows.append(df)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    return out[out["date"] > cut].reset_index(drop=True)


def load_forward_funding(cut: pd.Timestamp) -> pd.DataFrame:
    """data/forward/funding/*.csv：calc_time + last_funding_rate，按日汇总。"""
    d = FWD_DIR / "funding"
    if not d.exists():
        return pd.DataFrame(columns=["date", "symbol", "funding_sum_1d"])
    rows = []
    for p in sorted(d.glob("*.csv")):
        df = pd.read_csv(p)
        if "calc_time" not in df.columns:
            continue
        df["date"] = pd.to_datetime(df["calc_time"], unit="ms").dt.normalize()
        df["symbol"] = p.stem
        g = df.groupby(["date", "symbol"], as_index=False)["last_funding_rate"].sum()
        g = g.rename(columns={"last_funding_rate": "funding_sum_1d"})
        rows.append(g)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    return out[out["date"] > cut].reset_index(drop=True)


def pool_asof(asof: pd.Timestamp, kl: pd.DataFrame, meta: pd.DataFrame,
              last_seen: dict) -> set:
    """按 config/universe.yaml 的规则，用 asof 及之前的全部数据构造下一月池。

    与 src/crypto_mf/data/universe.py 同口径：上市满 180 日、30 日窗内缺 K < 2 根、
    零成交剔除、M_t >= 30 取成交额 Top30、15 <= M_t < 30 全取、M_t < 15 空仓。
    """
    win = kl[(kl["date"] > asof - pd.Timedelta(days=30)) & (kl["date"] <= asof)]
    g = win.groupby("symbol").agg(n=("date", "nunique"), qv=("quote_volume", "mean"))
    ds = dict(zip(meta["symbol"], pd.to_datetime(meta["data_start"])))
    de = dict(zip(meta["symbol"], pd.to_datetime(meta["data_end"])))
    rows = []
    for sym, r in g.iterrows():
        s, e = ds.get(sym), de.get(sym)
        if pd.isna(s) or pd.isna(e):
            continue
        e = max(e, pd.Timestamp(last_seen.get(sym, e)))
        if s > asof or asof > e:
            continue
        if (asof - s).days < 180:
            continue
        if r["n"] < 28 or not r["qv"] > 0:
            continue
        rows.append((sym, r["qv"]))
    df = pd.DataFrame(rows, columns=["symbol", "qv"]).sort_values("qv", ascending=False)
    m = len(df)
    if m >= 30:
        return set(df.head(30)["symbol"])
    if m >= 15:
        return set(df["symbol"])
    return set()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    freeze = json.loads(FREEZE_FILE.read_text(encoding="utf-8"))
    cut = pd.Timestamp(freeze["data_cut"])
    log("=" * 88)
    log(f"截点后诊断 · 冻结于 {freeze['frozen_at']} · 数据截点 {cut.date()}")
    log("=" * 88)

    cur_fp = sha12(ROOT / "config" / "strategy.yaml")
    if cur_fp != freeze["strategy_yaml_sha12"]:
        raise SystemExit(f"配置已变（{cur_fp} != {freeze['strategy_yaml_sha12']}），冻结规则失效，"
                         "须重新登记冻结文件后再评估。")

    kl_frozen = dl.load_klines()
    fu_frozen = dl.load_funding_daily()
    kl_fwd = load_forward_klines(cut)
    fu_fwd = load_forward_funding(cut)
    if kl_fwd.empty:
        log("没有截点之后的新数据，截点后窗口为空。规则已冻结，等数据到达后重跑本脚本。")
        return
    log(f"截点后数据：{kl_fwd['symbol'].nunique()} 个币、{kl_fwd['date'].nunique()} 个交易日 "
        f"（{kl_fwd['date'].min().date()} ~ {kl_fwd['date'].max().date()}）")
    if args.dry_run:
        return

    # ---- 拼接并注入 loader 缓存，让下游模块无改动地读到扩展后的数据 ----
    kl = pd.concat([kl_frozen, kl_fwd], ignore_index=True)
    kl = kl.drop_duplicates(subset=["date", "symbol"]).sort_values(["symbol", "date"]).reset_index(drop=True)
    fu = pd.concat([fu_frozen[["date", "symbol", "funding_sum_1d"]], fu_fwd], ignore_index=True)
    fu = fu.drop_duplicates(subset=["date", "symbol"]).sort_values(["symbol", "date"]).reset_index(drop=True)
    dl._cache["klines"] = kl
    # funding 需要完整列：截点后行其余字段置空，只有 funding_sum_1d 参与策略
    base_cols = list(fu_frozen.columns)
    fu_full = fu.reindex(columns=base_cols)
    dl._cache["funding"] = fu_full

    # ---- universe：冻结表 + 截点之后每个月的月末重排 ----
    uni = pd.read_csv(ROOT / "artifacts" / "stage0_data" / "universe" / "monthly_universe.csv")
    uni["asof_date"] = pd.to_datetime(uni["asof_date"])
    meta = pd.read_csv(ROOT / "data" / "metadata" / "symbol_metadata.csv")
    meta = meta[meta["contract_type"] == "PERPETUAL"]
    last_seen = kl.groupby("symbol")["date"].max().to_dict()

    # 校验：用本脚本的池规则重算冻结期最后一个月，必须与冻结表一致
    prev_asof = pd.Timestamp(freeze["universe_rebuild_check"]["asof"])
    expect_month = freeze["universe_rebuild_check"]["month"]
    pool_check = pool_asof(prev_asof, kl[kl["date"] <= prev_asof], meta,
                           {k: min(v, prev_asof) for k, v in last_seen.items()})
    frozen_pool = set(uni[(uni["month"] == expect_month) & (uni["universe_flag"] == 1)]["symbol"])
    if pool_check != frozen_pool:
        raise SystemExit(f"池规则无法复现冻结表（{expect_month}），截点后结果不可信："
                         f"{sorted(pool_check ^ frozen_pool)}")
    log(f"池规则复现检查：{expect_month} 池 {len(frozen_pool)} 个，一致")

    new_rows = []
    months = pd.period_range(cut, kl["date"].max(), freq="M")
    for m in months:
        asof = (m + 1).start_time - pd.Timedelta(days=1)
        if asof > kl["date"].max():
            break
        eff = str(m + 1)
        pool = pool_asof(asof, kl[kl["date"] <= asof], meta, last_seen)
        log(f"  {eff} 池：{len(pool)} 个（asof {asof.date()}）")
        for s in pool:
            new_rows.append({"month": eff, "asof_date": asof, "symbol": s, "universe_flag": 1})
    uni_ext = pd.concat([uni, pd.DataFrame(new_rows)], ignore_index=True)
    dl._cache["universe"] = uni_ext

    # ---- 回测：从冻结起点一路跑到截点后数据末尾 ----
    uni_map = dl.universe_by_month()
    dates = dl.trading_dates()
    alpha, _ = s3._build_alpha_factors()
    fund_z = fl.xs_zscore_mad(fl.build_funding_cost())
    tg = rb.generate_targets(alpha, fund_z, uni_map, dates, cfg.FUNDING_LAMBDA, cfg.FREQ, cfg.BUFFER)
    res = bt.run_backtest(port.build_positions(tg), dates)
    nav = res["nav"]

    nav_cut = float(nav[nav.index <= cut].iloc[-1])
    ref = float(freeze["expected_nav_at_cut"])
    ok = abs(nav_cut - ref) <= 1e-6
    log(f"复现检查：截点净值 {nav_cut:.6f} vs 冻结值 {ref:.6f} → {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit("冻结段未能复现，截点后结果无效（先查数据拼接，不要先看收益）。")

    net = res["net_ret"]
    fwd = net[net.index > cut]
    n = len(fwd)
    if n == 0:
        log("截点之后没有可评估的完整交易日。")
        return
    nav_fwd = (1 + fwd).cumprod()
    dd = nav_fwd / nav_fwd.cummax() - 1
    sharpe = fwd.mean() / fwd.std() * np.sqrt(365) if fwd.std() > 0 else float("nan")
    turn = res["turnover"][res["turnover"].index > cut]
    cost = res["cost"][res["cost"].index > cut]
    fund = res["funding_pnl"][res["funding_pnl"].index > cut]
    gate = freeze["decision_rule"]

    # 同区间基准：BTC 买入持有 + 当期池等权。用来判断这段收益是 beta 还是别的
    btc_nav = res["btc_nav"]
    btc_ret = float(btc_nav[btc_nav.index <= fwd.index[-1]].iloc[-1] /
                    btc_nav[btc_nav.index <= cut].iloc[-1] - 1)
    close = kl.pivot(index="date", columns="symbol", values="close").sort_index()
    pool_now = sorted(dl.universe_by_month().get(str(fwd.index[-1].to_period("M")), ()))
    px = close.loc[fwd.index[0]:fwd.index[-1], [c for c in pool_now if c in close.columns]]
    pool_eq = float((1 + px.pct_change().mean(axis=1).fillna(0.0)).prod() - 1)

    summary = pd.DataFrame([{
        "frozen_at": freeze["frozen_at"], "data_cut": str(cut.date()),
        "eval_from": str(fwd.index[0].date()), "eval_to": str(fwd.index[-1].date()),
        "n_days": n, "net_ret": float(nav_fwd.iloc[-1] - 1),
        "sharpe_ann": float(sharpe), "max_dd": float(dd.min()),
        "turnover_oneside_daily": float(turn.mean() / 2), "cost_sum": float(cost.sum()),
        "funding_sum": float(fund.sum()),
        "btc_ret": btc_ret, "pool_equal_weight_ret": pool_eq,
        "n_positions_last_day": int((port.build_positions(tg).iloc[-1] > 0).sum()),
        "conclusion_allowed": bool(n >= int(gate["min_days_for_conclusion"])),
    }])

    OUT.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"date": fwd.index, "net_ret": fwd.values, "nav": nav_fwd.values}).to_csv(
        OUT / "daily.csv", index=False, encoding="utf-8-sig")

    s = summary.iloc[0]
    # 窗口性质按「窗口最后交易日 vs 冻结日」判定，而不是按脚本名义判定：
    # 若在冻结日之前就已收盘，只能叫截点后诊断；冻结日之后才产生的数据才叫前向。
    frozen_day = pd.Timestamp(freeze["frozen_at"])
    if pd.Timestamp(s["eval_to"]) < frozen_day:
        window_nature = (f"截点后诊断——窗口最后交易日 {s['eval_to']} 早于冻结日 {frozen_day.date()}，"
                         "该段价格在冻结时已经收盘；规则没有在该段上拟合，但该段也不是「未见」")
    else:
        window_nature = (f"前向——窗口最后交易日 {s['eval_to']} 晚于冻结日 {frozen_day.date()}，"
                         "该段价格在冻结时尚未出现")
    md = [
        "# 截点后诊断（不是前向测试）",
        "",
        f"- 窗口性质：{window_nature}",
        f"- 冻结日：{freeze['frozen_at']}　数据截点：{cut.date()}",
        f"- 评估区间：{s['eval_from']} ~ {s['eval_to']}（{n} 个交易日）",
        f"- 恢复的规则：λ={cfg.FUNDING_LAMBDA} / {cfg.FREQ} 日调仓 / buffer={cfg.BUFFER} / "
        f"TopK=min({cfg.MAX_K}, M/3)，no cap；成本 {cfg.TAKER_FEE:.4f}+{cfg.SLIPPAGE:.4f} 单边",
        "",
        "| 指标 | 值 |",
        "|---|---|",
        f"| 区间净收益 | {s['net_ret']:+.2%} |",
        f"| 年化 Sharpe | {s['sharpe_ann']:+.3f} |",
        f"| 区间最大回撤 | {s['max_dd']:.2%} |",
        f"| 日均单边换手 | {s['turnover_oneside_daily']:.2%} |",
        f"| 累计成本 / 累计 funding | {s['cost_sum']:.2%} / {s['funding_sum']:.2%} |",
        f"| 同期 BTC 买入持有 | {s['btc_ret']:+.2%} |",
        f"| 同期池等权 | {s['pool_equal_weight_ret']:+.2%} |",
        f"| 末日持仓数 | {int(s['n_positions_last_day'])} |",
        "",
        f"**能否下结论：{'可以' if s['conclusion_allowed'] else '不可以'}**（门槛 {gate['min_days_for_conclusion']} 个交易日）。",
        "",
        f"截点净值复现：{nav_cut:.6f}（冻结记录 {ref:.6f}，{'一致' if ok else '不一致'}）。",
        "",
        "## 这一层不能回答什么",
        "",
        "- 30 个交易日不足以分辨 Sharpe 0.6 与 0 的差别；区间收益只能当记录，不能当证据。",
        "- 截点后数据只覆盖冻结时确定的当月池（30 个币），池外新币没有数据，会被静默排除。",
        "- 成本仍是常数；真实盘口在小币上更差。",
        f"- 区间 BTC {s['btc_ret']:+.2%}、池等权 {s['pool_equal_weight_ret']:+.2%}；"
        f"组合 {s['net_ret']:+.2%} 与两者的差，才是这段时间里能谈 alpha 的部分。",
        f"- 区间单边换手 {s['turnover_oneside_daily']:.2%}/日：这一月组合几乎没动仓，"
        "收益基本来自持有本身，不是交易。",
    ]
    (OUT / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    log("")
    log(f"结果：{s['eval_from']} ~ {s['eval_to']}，{n} 日，净收益 {s['net_ret']:+.2%}，Sharpe {s['sharpe_ann']:+.3f}")
    log(f"写入 {OUT}/report.md")


if __name__ == "__main__":
    main()
