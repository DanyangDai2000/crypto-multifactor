#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
0-D 数据处理 + 质量闸门（对齐数据字典 v1.4 · Binance 版）
================================================================

阶段 0 五步流水线：API → 字段查看 → 数据下载 → 数据处理 → universe。
本脚本是第 4 步「数据处理 + 质量闸门」：
    1. 读 data/raw/{symbol}.csv + data/raw/funding/{symbol}.csv 做两类质量检查
    2. 产出 data/quality/kline_quality_report.csv + funding_quality_report.csv
    3. status_final 二次分类（用 data_end 距今>30 天识别僵尸币/停更币）
    4. 回填 data_start / data_end / has_kline / has_funding / status_final 到 symbol_metadata.csv
    5. 控制台打印 0-D Go/No-Go 结论

质量检查口径（对齐数据字典 §2 必查空缺 + §3 必查异常）：
    Kline 空缺：OHLC 缺失 / volume·quote_volume 缺失 / 日期缺口 / 重复时间戳 / 近30日缺失率
    Kline 异常：价格≤0 / high<low / OHLC 顺序错 / volume·quote_volume<0 /
               quote_volume=0 但 volume>0 / 极端涨跌 / 长影线 / close_time<ts（12 列重下后生效）
    Funding 空缺：funding_rate 缺失 / calc_time 缺失 / interval 缺失 / 重复 calc_time
    Funding 异常：calc_time 不递增 / interval 非 1·4·8h

data_end 口径：最后「有成交」（quote_volume>0）的 K 线日期，而非最后一根 K 线。
    Binance 对下架合约继续生成占位 K 线（价格冻结、volume=0），用 ts.max() 会把僵尸币误判活跃。

status_final 分类规则（对齐数据字典 §4）：
    - 无 K 线            → invalid
    - K 线 < 180 根      → too_short
    - data_end 距今 > 30 天 → delisted（下架 / 僵尸 / 停更）
    - 否则              → trading

运行：
    .venv/bin/python scripts/quality_gate.py
    .venv/bin/python scripts/quality_gate.py --limit 20
"""

import os
import sys
import argparse
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from crypto_mf.paths import ARTIFACTS, DATA_META, RAW

META_PATH = str(DATA_META / "symbol_metadata.csv")
RAW_DIR = str(RAW / "klines")
FUNDING_DIR = str(RAW / "funding")
QUAL_DIR = str(ARTIFACTS / "stage0_data" / "quality")

MIN_BARS = 180            # too_short 阈值（§4）
DELIST_DAYS = 30          # data_end 距今 > 30 天判 delisted（§4）
MISSING_30D_N = 30        # 近 30 日窗口理论根数
EXTREME_RET = 0.5         # 单日 |涨跌幅| > 50% 标记（§3）
LONG_WICK = 0.5           # 长影线 (high-low)/close > 50% 标记（§3）

KLINE_REPORT_COLS = [
    "symbol", "base_asset", "has_kline", "n_bars", "data_start", "data_end",
    "n_missing_ohlc", "n_missing_vol", "n_dup_ts", "n_gaps", "missing_rate_30d",
    "n_price_le_0", "n_high_lt_low", "n_ohlc_order_bad", "n_vol_lt_0",
    "n_qv_zero_vol_pos", "n_extreme_return", "n_long_wick", "n_close_time_bad",
    "status_final",
]
FUNDING_REPORT_COLS = [
    "symbol", "base_asset", "has_funding", "n_rows", "fund_start", "fund_end",
    "n_missing_rate", "n_missing_calc", "n_missing_interval", "n_dup_calc",
    "n_decreasing", "n_bad_interval", "missing_rate",
]


def log(*a):
    print(*a, flush=True)


def now_utc():
    return datetime.now(timezone.utc).replace(tzinfo=None)  # naive UTC，避免与 naive data_end 相减报错


def check_kline(sym):
    """对单个 symbol 的 raw K 线做质量检查，返回 dict（含 data_end=最后有成交日）。"""
    p = os.path.join(RAW_DIR, f"{sym}.csv")
    rec = {"symbol": sym, "has_kline": 0, "n_bars": 0, "data_start": "", "data_end": "",
           "n_missing_ohlc": 0, "n_missing_vol": 0, "n_dup_ts": 0, "n_gaps": 0,
           "missing_rate_30d": None,
           "n_price_le_0": 0, "n_high_lt_low": 0, "n_ohlc_order_bad": 0,
           "n_vol_lt_0": 0, "n_qv_zero_vol_pos": 0, "n_extreme_return": 0,
           "n_long_wick": 0, "n_close_time_bad": None}
    if not os.path.exists(p):
        return rec
    df = pd.read_csv(p)
    rec["has_kline"] = 1
    rec["n_bars"] = len(df)
    if df.empty:
        return rec

    ts = pd.to_datetime(df["ts"], unit="ms")
    # data_end = 最后有成交日（quote_volume>0），非最后一根 K 线（防僵尸币占位 K 线）
    if "quote_volume" in df.columns:
        qv_raw = df["quote_volume"].fillna(0).to_numpy(float)
        active = ts[qv_raw > 0]
        data_end = active.max() if len(active) else ts.max()
    else:
        data_end = ts.max()
    rec["data_start"] = ts.min().strftime("%Y-%m-%d")
    rec["data_end"] = data_end.strftime("%Y-%m-%d")

    # ---- 空缺 ----
    ohlc_cols = [c for c in ["open", "high", "low", "close"] if c in df.columns]
    if ohlc_cols:
        rec["n_missing_ohlc"] = int(df[ohlc_cols].isna().any(axis=1).sum())
    vol_cols = [c for c in ["volume", "quote_volume"] if c in df.columns]
    if vol_cols:
        rec["n_missing_vol"] = int(df[vol_cols].isna().any(axis=1).sum())
    rec["n_dup_ts"] = int(df["ts"].duplicated().sum())

    # 日期缺口（相邻间隔 > 1 天）
    gaps_days = ts.sort_values().diff().dt.total_seconds().fillna(0).to_numpy() / 86400.0
    rec["n_gaps"] = int((gaps_days > 1.0001).sum())

    # 近 30 日缺失率（窗口 = [max(data_start, data_end-30d), data_end]，应有根数=窗口天数；
    # 上市不满 30 天的新币窗口从 data_start 起，避免把"未上市"误算成"缺失"）
    wstart = max(ts.min(), ts.max() - pd.Timedelta(days=MISSING_30D_N))
    n_window = int(((ts >= wstart) & (ts <= ts.max())).sum())
    expect_days = (ts.max() - wstart).days + 1
    rec["missing_rate_30d"] = round(max(0.0, 1 - n_window / max(1, expect_days)), 5)

    # ---- 异常 ----
    o = df["open"].to_numpy(float) if "open" in df.columns else None
    h = df["high"].to_numpy(float) if "high" in df.columns else None
    l = df["low"].to_numpy(float) if "low" in df.columns else None
    c = df["close"].to_numpy(float) if "close" in df.columns else None
    v = df["volume"].to_numpy(float) if "volume" in df.columns else None
    qv = df["quote_volume"].to_numpy(float) if "quote_volume" in df.columns else None

    if o is not None and h is not None and l is not None and c is not None:
        rec["n_price_le_0"] = int(((o <= 0) | (h <= 0) | (l <= 0) | (c <= 0)).sum())
        rec["n_high_lt_low"] = int((h < l).sum())
        rec["n_ohlc_order_bad"] = int(((h < o) | (h < c) | (l > o) | (l > c)).sum())
        prev = np.where(c[:-1] == 0, np.nan, c[:-1])
        ret = np.abs(c[1:] / prev - 1)
        rec["n_extreme_return"] = int(np.nansum(ret > EXTREME_RET))
        denom = np.where(c == 0, np.nan, c)
        rec["n_long_wick"] = int(np.nansum((h - l) / denom > LONG_WICK))
    if v is not None and qv is not None:
        rec["n_vol_lt_0"] = int(((v < 0) | (qv < 0)).sum())
        rec["n_qv_zero_vol_pos"] = int(((qv == 0) & (v > 0)).sum())

    # 12 列专属（close_time 校验，raw 重下 12 列后生效；现在 7 列则 None）
    if "close_time" in df.columns and "ts" in df.columns:
        rec["n_close_time_bad"] = int((df["close_time"] < df["ts"]).sum())

    return rec


def check_funding(sym):
    """对单个 symbol 的 funding 做质量检查，返回 dict。"""
    p = os.path.join(FUNDING_DIR, f"{sym}.csv")
    rec = {"symbol": sym, "has_funding": 0, "n_rows": 0, "fund_start": "", "fund_end": "",
           "n_missing_rate": 0, "n_missing_calc": 0, "n_missing_interval": 0,
           "n_dup_calc": 0, "n_decreasing": 0, "n_bad_interval": 0, "missing_rate": None}
    if not os.path.exists(p):
        return rec
    df = pd.read_csv(p)
    rec["has_funding"] = 1
    rec["n_rows"] = len(df)
    if df.empty:
        return rec

    calc = pd.to_datetime(df["calc_time"], unit="ms")
    rec["fund_start"] = calc.min().strftime("%Y-%m-%d")
    rec["fund_end"] = calc.max().strftime("%Y-%m-%d")

    if "last_funding_rate" in df.columns:
        rec["n_missing_rate"] = int(df["last_funding_rate"].isna().sum())
    if "calc_time" in df.columns:
        rec["n_missing_calc"] = int(df["calc_time"].isna().sum())
    if "funding_interval_hours" in df.columns:
        rec["n_missing_interval"] = int(df["funding_interval_hours"].isna().sum())
        rec["n_bad_interval"] = int((~df["funding_interval_hours"].isin([1, 4, 8])).sum())
    rec["n_dup_calc"] = int(df["calc_time"].duplicated().sum())
    if len(calc) > 1:
        rec["n_decreasing"] = int((calc.diff().dt.total_seconds() < 0).sum())

    # 主区间缺失率（按实际 interval 算理论根数：8h→3根/天，4h→6根/天，1h→24根/天）
    if "funding_interval_hours" in df.columns and df["funding_interval_hours"].notna().any():
        interval = float(df["funding_interval_hours"].mode().iloc[0])
    else:
        interval = 8.0
    per_day = 24.0 / interval
    span_days = (calc.max() - calc.min()).days + 1
    rec["missing_rate"] = round(max(0.0, 1 - len(df) / max(1.0, per_day * span_days)), 5)

    return rec


def classify_final(has_kline, n_bars, data_end, now):
    """按数据字典 §4 二次分类 status_final。"""
    if not has_kline:
        return "invalid"
    if n_bars < MIN_BARS:
        return "too_short"
    if data_end:
        try:
            de = pd.to_datetime(data_end)
            if (now - de).days > DELIST_DAYS:
                return "delisted"
        except Exception:
            pass
    return "trading"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 个币（0=全部）")
    ap.add_argument("--no-writeback", action="store_true", help="不回写 symbol_metadata.csv")
    args = ap.parse_args()

    now = now_utc()
    log("=" * 70)
    log("阶段 0-D 数据处理 + 质量闸门（v1.4 · Binance）")
    log(f"时间: {now.strftime('%Y-%m-%d %H:%M UTC')}")
    log("=" * 70)

    meta = pd.read_csv(META_PATH)
    meta = meta[meta["contract_type"] == "PERPETUAL"].copy()
    log(f"[1] crypto 永续：{len(meta)} 个（contract_type=PERPETUAL）")
    if args.limit:
        meta = meta.head(args.limit)
        log(f"    （--limit 只处理前 {args.limit} 个）")

    # ---- Kline 质量检查 ----
    log("\n[2] Kline 质量检查（读 data/raw）...")
    krecs = [check_kline(r["symbol"]) for _, r in meta.iterrows()]
    kdf = pd.DataFrame(krecs, columns=KLINE_REPORT_COLS)
    kdf["base_asset"] = meta["base_asset"].values
    log(f"    完成 {len(kdf)} 个币，有 K 线 {int((kdf['has_kline'] == 1).sum())} 个")

    # ---- Funding 质量检查 ----
    log("\n[3] Funding 质量检查（读 data/raw/funding）...")
    frecs = [check_funding(r["symbol"]) for _, r in meta.iterrows()]
    fdf = pd.DataFrame(frecs, columns=FUNDING_REPORT_COLS)
    fdf["base_asset"] = meta["base_asset"].values
    log(f"    完成 {len(fdf)} 个币，有 funding {int((fdf['has_funding'] == 1).sum())} 个")

    # ---- status_final 二次分类 + 回填 ----
    log("\n[4] status_final 二次分类（§4）+ 回填 metadata")
    sym_final = {}
    for _, row in kdf.iterrows():
        sym_final[row["symbol"]] = classify_final(
            row["has_kline"], row["n_bars"], row["data_end"], now)
    kdf["status_final"] = kdf["symbol"].map(sym_final)

    meta["status_final"] = meta["symbol"].map(sym_final)
    meta["data_start"] = meta["symbol"].map(kdf.set_index("symbol")["data_start"])
    meta["data_end"] = meta["symbol"].map(kdf.set_index("symbol")["data_end"])
    meta["has_kline"] = meta["symbol"].map(kdf.set_index("symbol")["has_kline"]).fillna(0).astype(int)
    meta["has_funding"] = meta["symbol"].map(fdf.set_index("symbol")["has_funding"]).fillna(0).astype(int)

    vc = pd.Series(list(sym_final.values())).value_counts()
    log(f"    status_final 分布：{dict(vc)}")

    # ---- 写产物 ----
    os.makedirs(QUAL_DIR, exist_ok=True)
    kdf[KLINE_REPORT_COLS].to_csv(os.path.join(QUAL_DIR, "kline_quality_report.csv"), index=False)
    fdf[FUNDING_REPORT_COLS].to_csv(os.path.join(QUAL_DIR, "funding_quality_report.csv"), index=False)
    log(f"[5] 已写 data/quality/kline_quality_report.csv（{len(kdf)} 行）")
    log(f"     已写 data/quality/funding_quality_report.csv（{len(fdf)} 行）")
    if not args.no_writeback:
        meta.to_csv(META_PATH, index=False)
        log(f"     已回填 status_final / data_start / data_end / has_kline / has_funding 到 {META_PATH}")

    # ---- Go / No-Go（对齐 §5）----
    log("\n" + "=" * 70)
    log("0-D Go / No-Go 结论")
    log("=" * 70)
    n_kline = int((kdf["has_kline"] == 1).sum())
    n_fund = int((fdf["has_funding"] == 1).sum())
    avg_miss30 = kdf["missing_rate_30d"].dropna().mean() if kdf["missing_rate_30d"].notna().any() else 1.0
    avg_fund_miss = fdf["missing_rate"].dropna().mean() if fdf["missing_rate"].notna().any() else 1.0
    n_delisted = int((meta["status_final"] == "delisted").sum())
    n_invalid = int((meta["status_final"] == "invalid").sum())
    n_too_short = int((meta["status_final"] == "too_short").sum())
    n_bad_ohlc = int((kdf[["n_price_le_0", "n_high_lt_low", "n_ohlc_order_bad", "n_vol_lt_0"]].sum(axis=1) > 0).sum())

    checks = [
        ("可生成 kline_quality_report.csv", len(kdf) > 0),
        ("可生成 funding_quality_report.csv", len(fdf) > 0),
        ("主区间 OHLCV 完整率 ≥ 99%（近30日缺失率均值 < 1%）", avg_miss30 < 0.01),
        ("Funding 主区间缺失率 < 5%", avg_fund_miss < 0.05),
        ("status_final 二次分类完成（识别 delisted / invalid / too_short）", (n_delisted + n_invalid + n_too_short) > 0),
    ]
    for name, ok in checks:
        log(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    log(f"    有 K 线 {n_kline} / funding {n_fund}；近30日缺失率均值={avg_miss30:.4f}；funding 缺失率均值={avg_fund_miss:.4f}")
    log(f"    status_final：delisted={n_delisted}  invalid={n_invalid}  too_short={n_too_short}  trading={int((meta['status_final'] == 'trading').sum())}")
    log(f"    含异常 OHLCV 的币数={n_bad_ohlc}（可解释：下架占位 K 线 / 早期缺月，见质量报告）")
    go = all(c for _, c in checks)
    log("结论：" + ("GO —— 进入 0-E Universe 构造" if go else "NO-GO —— 命中 FAIL"))
    return 0 if go else 1


if __name__ == "__main__":
    sys.exit(main())
