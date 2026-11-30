#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
无未来函数（防前视）验证：检查 monthly_universe.csv 是否 point-in-time 正确。

验证项：
    A1  入池币未上市不入池（data_start <= asof_date）
    A2  入池币满足成熟期（180 根日 K = days_since_start >= 179，根数 = 日历天数 + 1）
    A3  入池币无 exclude_reason（合格才入池）
    A4  入池币未下架（data_end >= asof_date）
    A5  不合格币（eligible=0）必须有 exclude_reason
    B   抽查 3 个月，重算「最后 30 根 K 线 quote_volume 均值」vs 表内 avg_quote_volume_30d

口径（对齐 build_universe.py）：
    - avg_quote_volume_30d = 最后 30 根 K 线（截至月末那根，含）的 quote_volume 均值
    - missing_rate_30d = 30 自然日窗口内的实际根数 / 30
    - 月末 = to_timestamp(how="end")，asof_date 字符串转 datetime 为当日 00:00（与月末 23:59 差 < 1 天，days 取整一致）

运行：
    .venv/bin/python scripts/verify_no_lookahead.py
"""

import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from crypto_mf.paths import ARTIFACTS, DATA_META, RAW

META_PATH = str(DATA_META / "symbol_metadata.csv")
UNI_PATH = str(ARTIFACTS / "stage0_data" / "universe" / "monthly_universe.csv")
RAW_DIR = str(RAW / "klines")

SPOT_MONTHS = ["2020-09", "2023-06", "2026-10"]   # 抽查：起点 / 中间 / 最新
MIN_BARS = 180
TOL = 1e-6                                        # 相对误差容差


def log(*a):
    print(*a, flush=True)


def main():
    log("=" * 70)
    log("无未来函数（防前视）验证")
    log(f"时间: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    log("=" * 70)

    meta = pd.read_csv(META_PATH)
    de_map = dict(zip(meta["symbol"], pd.to_datetime(meta["data_end"], errors="coerce")))
    uni = pd.read_csv(UNI_PATH)
    uni["asof"] = pd.to_datetime(uni["asof_date"], errors="coerce")
    uni["ds"] = pd.to_datetime(uni["data_start"], errors="coerce")
    uni["de"] = uni["symbol"].map(de_map)   # data_end 在 metadata，不在 universe 表

    fails = []

    # ---- A 类：元数据一致性（全量）----
    inpool = uni[uni["universe_flag"] == 1]
    log(f"\n[A] 入池记录 {len(inpool)} 条，全量检查元数据一致性：")

    bad = inpool[inpool["ds"] > inpool["asof"]]
    log(f"  A1 未上市入池（data_start > asof_date）：{len(bad)}")
    if len(bad):
        fails.append(("A1", len(bad)))

    # 成熟期口径 = 180 根日 K；根数 = 日历天数 + 1（首根算第 1 根），
    # 故 days_since_start（日历天差）下界 = MIN_BARS - 1 = 179。
    bad = inpool[inpool["days_since_start"] < MIN_BARS - 1]
    log(f"  A2 未满 {MIN_BARS} 根日 K 入池（days_since_start < {MIN_BARS - 1}）：{len(bad)}")
    if len(bad):
        fails.append(("A2", len(bad)))

    bad = inpool[inpool["exclude_reason"].fillna("").ne("")]
    log(f"  A3 入池但带 exclude_reason：{len(bad)}")
    if len(bad):
        fails.append(("A3", len(bad)))

    bad = inpool[inpool["de"] < inpool["asof"]]
    log(f"  A4 下架后入池（data_end < asof_date）：{len(bad)}")
    if len(bad):
        fails.append(("A4", len(bad)))

    ineligible = uni[uni["eligible_flag"] == 0]
    bad = ineligible[ineligible["exclude_reason"].fillna("").eq("")]
    log(f"  A5 不合格但无 exclude_reason：{len(bad)}")
    if len(bad):
        fails.append(("A5", len(bad)))

    # days_since_start 一致性：应等于 (asof_date - data_start).days
    uni_valid = uni.dropna(subset=["ds", "asof"])
    calc_days = (uni_valid["asof"] - uni_valid["ds"]).dt.days
    bad = uni_valid[calc_days != uni_valid["days_since_start"]]
    log(f"  A6 days_since_start 与 (asof - data_start) 不一致：{len(bad)}")
    if len(bad):
        fails.append(("A6", len(bad)))

    # ---- B 类：抽查 3 个月重算 30 日成交额 ----
    log(f"\n[B] 抽查 {SPOT_MONTHS}，重算「最后 30 根 K 线 quote_volume 均值」vs 表内值：")
    for m in SPOT_MONTHS:
        sub = inpool[inpool["month"] == m]
        if not len(sub):
            log(f"  {m}：无入池记录，跳过")
            continue
        max_rel = 0.0
        n_checked = 0
        for _, r in sub.iterrows():
            p = os.path.join(RAW_DIR, f"{r['symbol']}.csv")
            if not os.path.exists(p):
                continue
            d = pd.read_csv(p, usecols=["ts", "quote_volume"])
            d["date"] = pd.to_datetime(d["ts"], unit="ms")
            d = d.drop_duplicates(subset=["date"]).sort_values("date")
            d = d[d["date"] <= r["asof"]]            # 只用构造日（含）之前
            last30 = d["quote_volume"].tail(30)      # 最后 30 根，与脚本 qv[pos-30:pos] 一致
            if len(last30) < 30:
                continue
            calc = float(last30.mean())
            tab = float(r["avg_quote_volume_30d"])
            rel = abs(calc - tab) / max(abs(tab), 1e-12)
            max_rel = max(max_rel, rel)
            n_checked += 1
        log(f"  {m}：{len(sub)} 个入选币，重算 {n_checked} 个，最大相对误差 = {max_rel:.2e}")
        if n_checked and max_rel > TOL:
            fails.append((f"B-{m}", max_rel))

    # ---- 结论 ----
    log("\n" + "=" * 70)
    log("无前视验证 Go / No-Go 结论")
    log("=" * 70)
    if fails:
        for name, val in fails:
            log(f"  [FAIL] {name}: {val}")
        log("结论：NO-GO —— 发现前视 / 一致性异常，需修复")
        return 1
    log("  [PASS] A 类元数据一致性（未上市/未满180/下架后均不入池，不合格必有原因）")
    log("  [PASS] B 类 30 日成交额重算与表内一致（无前视）")
    log("结论：GO —— 无未来函数，universe point-in-time 正确")
    return 0


if __name__ == "__main__":
    sys.exit(main())
