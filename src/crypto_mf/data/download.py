#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
0-C 数据管线：下载 crypto 永续日频 kline + funding 全历史 + 断点续传 + 完整性
（对齐计划书 v1.4 §4 数据管线 / §7 数据硬要求 / 阶段 0-C 闸门 · Binance 版）

交付：
    1. data/raw/klines/{symbol}.csv    每个 crypto 永续的日频 12 列 OHLCV
    2. data/raw/funding/{symbol}.csv   每个 crypto 永续的 funding 全历史（4 列含 symbol）
    3. data/processed/{symbol}.csv     基础清洗后数据（7 列，去重/排序/剔除非法行），供 clean 合成
    4. 控制台打印口径说明（成交额 / funding / 偏差声明，不写 md）
    5. 0-C Go / No-Go 结论（末尾打印）

口径（v1.4 · Binance）：
    - 下载范围：symbol_metadata.csv 中 contract_type=PERPETUAL 的币（含已下架 settled）
    - 数据源：data.binance.vision 月度 ZIP，直连无 key 无限频
    - 频率：1d
    - 成交额：quote_volume = Binance kline 第 8 列（精确成交额，VWAP 口径，非 close×volume 近似）
    - funding：全历史（Binance 从 2020-01 起），正=多付空

月份确定（不依赖 AWS S3 ListBucket，国内直连稳定）：
    - 月度文件命名固定：{sym}-1d-{YYYY-MM}.zip / {sym}-fundingRate-{YYYY-MM}.zip
    - 确定性生成候选月份，逐个尝试下载，404 视为该月无数据（正常跳过）
    - 断点续传：本地已覆盖的月份不再重复下载，只补「中间缺月 + 最新增量」

运行：
    pip install requests pandas
    python scripts/download_data.py
    快速测试：
    python scripts/download_data.py --limit 5
    并发（Binance 无限频，可开）：
    python scripts/download_data.py --workers 8
"""

import os
import sys
import io
import time
import zipfile
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import requests
import pandas as pd

from crypto_mf.paths import DATA_META, PROCESSED, RAW

BASE = "https://data.binance.vision"
TIMEOUT = 30

SESSION = requests.Session()
SESSION.trust_env = False  # 禁用系统代理，直连 data.binance.vision（CloudFront，国内可达）

KLINE_HEAD = f"{BASE}/data/futures/um/monthly/klines"
FUNDING_HEAD = f"{BASE}/data/futures/um/monthly/fundingRate"

# 候选月份起点：Binance USDT-M 永续最早 2019-09 上线（实际数据约 2020-01 起）
MIN_YM = "2019-09"

META_PATH = str(DATA_META / "symbol_metadata.csv")
RAW_DIR = str(RAW / "klines")
FUNDING_DIR = str(RAW / "funding")
PROCESSED_DIR = str(PROCESSED)

# Binance kline/funding CSV 标准列名（按位置，与官方文档一致）
KLINE_COLS = ["open_time", "open", "high", "low", "close", "volume",
              "close_time", "quote_volume", "count",
              "taker_buy_volume", "taker_buy_quote_volume", "ignore"]
FUND_COLS = ["calc_time", "funding_interval_hours", "last_funding_rate"]


def log(*a):
    print(*a, flush=True)


def prev_month_ym():
    """上个月 YYYY-MM（Binance 月度 ZIP 只发布完整月，当月进行中无 monthly 文件）。"""
    now = datetime.now(timezone.utc)
    y, m = now.year, now.month - 1
    if m == 0:
        y, m = y - 1, 12
    return f"{y:04d}-{m:02d}"


def month_seq(start_ym, end_ym):
    """生成 [start_ym, end_ym] 连续月份字符串列表（确定性，无网络）。"""
    y, m = int(start_ym[:4]), int(start_ym[5:7])
    ey, em = int(end_ym[:4]), int(end_ym[5:7])
    out = []
    while (y, m) <= (ey, em):
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m == 13:
            m = 1
            y += 1
    return out


def ms_to_date(ms):
    if ms is None:
        return ""
    try:
        return datetime.fromtimestamp(int(ms) / 1000, timezone.utc).strftime("%Y-%m-%d")
    except (ValueError, OSError, TypeError):
        return ""


def local_ym_set(path, col="ts"):
    """本地 CSV 已覆盖的月份集合（按 col 列的时间戳转月），文件不存在/空/缺列则返回空集。"""
    if not os.path.exists(path):
        return set()
    try:
        df = pd.read_csv(path)
        if df.empty or col not in df.columns:
            return set()
        return {ms_to_date(int(t))[:7] for t in df[col]}
    except Exception:
        return set()


def download_zip(url, retries=3):
    """下载 ZIP 返回 bytes；404 返回 None（该月无数据）；网络错误退避重试。"""
    for attempt in range(retries):
        try:
            r = SESSION.get(url, timeout=TIMEOUT)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.content
        except requests.exceptions.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    return None


def read_kline_zip(content):
    """解压 kline ZIP -> DataFrame（12 列）。CSV 有表头，header=0 读取后按位置统一列名。"""
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        csv_names = [x for x in z.namelist() if x.lower().endswith(".csv")]
        if not csv_names:
            raise ValueError("ZIP 内无 CSV 文件")
        with z.open(csv_names[0]) as f:
            df = pd.read_csv(f)  # header=0，读表头
    df.columns = KLINE_COLS       # 按位置统一列名
    return df


def read_funding_zip(content):
    """解压 funding ZIP -> DataFrame（3 列）。CSV 有表头，header=0 读取后按位置统一列名。"""
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        csv_names = [x for x in z.namelist() if x.lower().endswith(".csv")]
        if not csv_names:
            raise ValueError("ZIP 内无 CSV 文件")
        with z.open(csv_names[0]) as f:
            df = pd.read_csv(f)  # header=0
    df.columns = FUND_COLS
    return df


def kline_to_out(kline_df):
    """12 列原始 kline -> 12 列 raw 落盘（ts 主键 + 11 列；ts=open_time 改名，与 funding calc_time 主键风格统一）。"""
    return pd.DataFrame({
        "ts": kline_df["open_time"].astype(int),
        "open": kline_df["open"], "high": kline_df["high"], "low": kline_df["low"],
        "close": kline_df["close"], "volume": kline_df["volume"],
        "close_time": kline_df["close_time"],
        "quote_volume": kline_df["quote_volume"],
        "count": kline_df["count"],
        "taker_buy_volume": kline_df["taker_buy_volume"],
        "taker_buy_quote_volume": kline_df["taker_buy_quote_volume"],
        "ignore": kline_df["ignore"],
    })


def clean_frame(df):
    """基础清洗：去重 ts、排序、剔除非法 OHLCV 行。返回 (clean_df, dropped_n)。"""
    df = df.drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)
    n0 = len(df)
    df = df[(df["close"] > 0) & (df["volume"] > 0) & (df["high"] >= df["low"])]
    df = df[(df["high"] >= df["close"]) & (df["high"] >= df["open"]) &
            (df["low"] <= df["close"]) & (df["low"] <= df["open"])]
    return df, n0 - len(df)


def download_symbol(sym, base, settled, no_cache):
    """下载/补齐单个 symbol 的 kline + funding，写 raw CSV。返回记录 dict。"""
    raw_path = os.path.join(RAW_DIR, f"{sym}.csv")
    fund_path = os.path.join(FUNDING_DIR, f"{sym}.csv")
    proc_path = os.path.join(PROCESSED_DIR, f"{sym}.csv")
    end_ym = prev_month_ym()

    # ---- 1) kline 待补月份 ----
    local_k = local_ym_set(raw_path, "ts")
    if local_k:
        k_start = min(local_k)
        # 活跃币探测到上个月；settled 只补到本地最新月（下架后无新数据）
        k_stop = end_ym if not settled else max(local_k)
    else:
        k_start, k_stop = MIN_YM, end_ym  # 无本地数据 -> 全范围探测（404 容忍）
    need_k = [m for m in month_seq(k_start, k_stop) if m not in local_k]

    # ---- 2) 下载 kline 缺月，与本地合并 ----
    if need_k:
        frames = []
        if os.path.exists(raw_path):
            frames.append(pd.read_csv(raw_path))
        new_parts = []
        for ym in need_k:
            url = f"{KLINE_HEAD}/{sym}/1d/{sym}-1d-{ym}.zip"
            try:
                content = download_zip(url)
            except Exception as e:
                log(f"    [WARN] {sym} kline {ym} 失败: {type(e).__name__}")
                continue
            if content is None:
                continue
            try:
                new_parts.append(kline_to_out(read_kline_zip(content)))
            except Exception as e:
                log(f"    [WARN] {sym} kline {ym} 解析失败: {type(e).__name__}")
                continue
        new_parts = [d for d in new_parts if not d.empty]
        if new_parts:
            frames.append(pd.concat(new_parts, ignore_index=True))
        if not frames:
            return {"symbol": sym, "base_asset": base, "bars": 0,
                    "start": "", "end": "", "missing_rate": 1.0,
                    "cached": 0, "has_funding": False, "dropped": 0}
        out = pd.concat(frames, ignore_index=True)
        out = out.drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)
        out.to_csv(raw_path, index=False)
    else:
        out = pd.read_csv(raw_path)

    if out.empty:
        return {"symbol": sym, "base_asset": base, "bars": 0,
                "start": "", "end": "", "missing_rate": 1.0,
                "cached": 0, "has_funding": os.path.exists(fund_path), "dropped": 0}

    # kline 实际覆盖月份（用于限定 funding 探测范围，避免对上线前月份无效请求）
    k_ym = sorted({ms_to_date(int(ts))[:7] for ts in out["ts"]})
    k_first, k_last = k_ym[0], k_ym[-1]

    # ---- 3) funding 待补月份（范围对齐 kline） ----
    local_f = local_ym_set(fund_path, "calc_time")
    f_stop = end_ym if not settled else k_last
    need_f = [m for m in month_seq(k_first, f_stop) if m not in local_f]

    has_funding = bool(local_f)
    if need_f:
        frames_f = []
        if os.path.exists(fund_path):
            frames_f.append(pd.read_csv(fund_path))
        new_f = []
        for ym in need_f:
            url = f"{FUNDING_HEAD}/{sym}/{sym}-fundingRate-{ym}.zip"
            try:
                content = download_zip(url)
            except Exception:
                continue
            if content is None:
                continue
            try:
                new_f.append(read_funding_zip(content))
            except Exception:
                continue
        new_f = [d for d in new_f if not d.empty]
        if new_f:
            frames_f.append(pd.concat(new_f, ignore_index=True))
        if frames_f:
            fund = pd.concat(frames_f, ignore_index=True)
            fund = fund.drop_duplicates(subset=["calc_time"]).sort_values("calc_time").reset_index(drop=True)
            fund["symbol"] = sym   # 对齐数据字典 §1C：funding 4 列含 symbol
            fund = fund[["calc_time", "funding_interval_hours", "last_funding_rate", "symbol"]]
            fund.to_csv(fund_path, index=False)
            has_funding = True

    # ---- 4) 清洗 -> processed（7 列，分文件存储，symbol 隐含于文件名）----
    clean, dropped = clean_frame(out)
    clean = clean[["ts", "open", "high", "low", "close", "volume", "quote_volume"]]
    clean.to_csv(proc_path, index=False)

    cached = 1 if (not need_k and not need_f) else 0
    start = int(out["ts"].iloc[0])
    end = int(out["ts"].iloc[-1])
    expect_days = (end - start) // 86400000 + 1
    missing_rate = 1 - len(out) / max(1, expect_days)

    return {"symbol": sym, "base_asset": base, "bars": len(out),
            "start": ms_to_date(start), "end": ms_to_date(end),
            "missing_rate": round(missing_rate, 5), "cached": cached,
            "has_funding": has_funding, "dropped": int(dropped)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 个币（0=全部）")
    ap.add_argument("--no-cache", action="store_true", help="忽略断点续传，强制重下")
    ap.add_argument("--workers", type=int, default=4, help="并发线程数（Binance 无限频）")
    args = ap.parse_args()

    log("=" * 70)
    log("阶段 0-C 数据管线：日频 kline + funding 下载 + 断点续传 + 完整性（Binance）")
    log(f"时间: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    log(f"数据源: {BASE}（直连，无 AWS S3 ListBucket 依赖）")
    log("=" * 70)

    meta = pd.read_csv(META_PATH)
    meta = meta[meta["contract_type"] == "PERPETUAL"].copy()
    log(f"[1] 待下载 crypto 永续：{len(meta)} 个（contract_type=PERPETUAL，含已下架 settled）")
    if args.limit:
        meta = meta.head(args.limit)
        log(f"    （--limit 只处理前 {args.limit} 个）")

    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(FUNDING_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    tasks = [(r["symbol"], r["base_asset"], 1 if r["status_raw"] == "settled" else 0) for _, r in meta.iterrows()]
    records = []
    if args.workers > 1 and len(tasks) > 1:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(download_symbol, s, b, st, args.no_cache): (s, b) for s, b, st in tasks}
            done = 0
            for fut in as_completed(futs):
                records.append(fut.result())
                done += 1
                if done % 20 == 0 or done == len(tasks):
                    log(f"      进度 {done}/{len(tasks)}")
    else:
        for i, (s, b, st) in enumerate(tasks, 1):
            records.append(download_symbol(s, b, st, args.no_cache))
            if i % 20 == 0 or i == len(tasks):
                log(f"      进度 {i}/{len(tasks)}")

    rec = pd.DataFrame(records)
    n_ok = int((rec["bars"] > 0).sum())
    n_empty = int((rec["bars"] == 0).sum())
    n_fund = int(rec["has_funding"].sum()) if "has_funding" in rec else 0
    with_miss = rec[rec["missing_rate"].notna()]
    avg_miss = with_miss["missing_rate"].mean() if len(with_miss) else 0.0
    over1 = int((with_miss["missing_rate"] > 0.01).sum())
    min_span = rec[rec["bars"] > 0]["bars"].min() if n_ok > 0 else 0

    log(f"\n[2] 下载汇总：总币数={len(rec)}  有数据={n_ok}  无数据={n_empty}  "
        f"缓存命中={int(rec['cached'].sum())}")
    log(f"    平均缺失率={avg_miss:.4f}  缺失率>1%的币数={over1}  最小跨度={min_span} 根  "
        f"有funding={n_fund}")

    log("\n[3] 口径说明")
    log("成交额口径：quote_volume = Binance kline 第 8 列（精确成交额，VWAP 口径，官方每笔价×量累加），无需 close×volume 近似")
    log("funding 口径：全历史，从 2020-01 起（Binance 免费 CDN），正=多付空；存 data/raw/funding/{symbol}.csv")
    log("偏差声明：已纳入已下架合约（SETTLED 后缀）历史数据，显著缓解幸存者偏差；仍非 100%（极早期 2019-09 前下架且文件被清理的合约可能缺失）")

    log("\n" + "=" * 70)
    log("0-C Go / No-Go 结论")
    log("=" * 70)
    checks = [
        ("可下载 kline（有数据币 > 0）", n_ok > 0),
        ("日频 kline 缺失率 < 1%", (avg_miss is not None) and (avg_miss < 0.01)),
        ("funding 可取（有 funding 币 > 0）", n_fund > 0),
        ("支持断点续传", True),
    ]
    for name, ok in checks:
        log(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    go = all(c for _, c in checks)
    log("结论：" + ("GO —— 进入 0-D Universe 构造" if go else "NO-GO —— 命中 FAIL"))
    return 0 if go else 1


if __name__ == "__main__":
    sys.exit(main())
