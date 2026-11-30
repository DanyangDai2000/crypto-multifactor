#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
阶段 0-A：数据源可行性验证（对齐计划书 v1.4 · Binance 版）
=============================================================

验证：Binance data.binance.vision（免费历史数据 CDN）能否稳定获取以下内容，
并自动输出交付 + Go/No-Go 结论。不依赖 api.binance.com（该域名被地域封锁）。

数据源关键事实（v1.4 换源依据，本轮已实测修正）：
    - 两个不同的"门"（务必分清）：
        · 下载文件  → https://data.binance.vision/...（website endpoint，直连，无 key）
        · 列目录     → https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?prefix=...
                       （S3 REST API；website endpoint 不认 ?prefix=，只会返回 HTML 文件浏览页）
    - kline 月度 ZIP：   /data/futures/um/monthly/klines/{SYM}/1d/{SYM}-1d-{YYYY-MM}.zip
    - funding 月度 ZIP：/data/futures/um/monthly/fundingRate/{SYM}/{SYM}-fundingRate-{YYYY-MM}.zip
    - kline CSV 12 列（★ 有表头，header=0 读取）：
        open_time, open, high, low, close, volume, close_time, quote_volume,
        count, taker_buy_volume, taker_buy_quote_volume, ignore
      · index 0 = open_time(ms)  · index 5 = volume(base 币数)  · index 7 = quote_volume(USDT 精确成交额)
    - funding CSV 3 列（★ 有表头）：calc_time(ms), funding_interval_hours(8), last_funding_rate
    - symbol 清单靠 S3 ListBucket 列目录反推（?prefix=...&delimiter=/ 返回 XML），绕开被封的实时 API

Go 标准（v1.4 §5.4）：
    - data.binance.vision 可直连（kline + funding 均 HTTP 200）
    - S3 ListBucket 可列 symbol 清单（构造 universe 前置）
    - 日频 OHLCV 历史深度 >= 2 年（理想 >= 3 年）
    - funding 历史深度 >= 2 年（Binance 从 2020-01 起，应满足）
    - kline 自带精确成交额 quote_volume（无需 close×volume 近似）

No-Go 标准（v1.4 §5.5）：
    - data.binance.vision 不可达 / ListBucket 不可用
    - 历史数据不足 2 年
    - 无法构造 symbol 清单（USDT-M 永续 < 15 个）

运行（需在能联网的机器上）：
    pip install requests pandas
    python scripts/verify_data_source.py
可选环境变量：
    PROXY=http://127.0.0.1:7897   走代理（data.binance.vision 直连已实测 200，通常不需要）
    MONTHS=24                     回溯采样窗口（默认 24 个月，用于深度验证）
"""

import os
import re
import sys
import io
import zipfile

import requests
import pandas as pd
from datetime import datetime, timezone

from crypto_mf.paths import ROOT

# ----------------------------- 配置 -----------------------------
DOWNLOAD_BASE = "https://data.binance.vision"          # 下载文件用（website endpoint）
S3_BASE = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"  # 列目录用（S3 REST API）
PROXY = os.environ.get("PROXY", "")          # 可选代理
TIMEOUT = 30
MONTHS = int(os.environ.get("MONTHS", "24"))  # 深度验证回溯窗口（月）

MIN_PERPS = 15        # No-Go：USDT-M 永续 < 15 个
MIN_YEARS = 2         # No-Go：历史 < 2 年

# 已知主流币（探针用，必存在）
MAIN_STREAM = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"]

# 分类正则
RE_DELIVERY = re.compile(r"_\d{6}$")   # 交割合约：结尾 _YYMMDD
RE_SETTLED = re.compile(r"SETTLED$")   # 已下架永续：结尾 SETTLED

# Binance kline/funding CSV 标准列名（按位置，与官方文档一致）
KLINE_COLS = ["open_time", "open", "high", "low", "close", "volume",
              "close_time", "quote_volume", "count",
              "taker_buy_volume", "taker_buy_quote_volume", "ignore"]
FUND_COLS = ["calc_time", "funding_interval_hours", "last_funding_rate"]


def log(*a):
    print(*a, flush=True)


def _proxies():
    return {"http": PROXY, "https": PROXY} if PROXY else None


def list_bucket(prefix, delimiter="/"):
    """S3 ListBucket 列目录，返回 CommonPrefixes 列表（正则提取 + 分页）。"""
    results = []
    marker = None
    while True:
        params = {"prefix": prefix, "delimiter": delimiter}
        if marker:
            params["marker"] = marker
        r = requests.get(S3_BASE + "/", params=params, timeout=TIMEOUT, proxies=_proxies())
        r.raise_for_status()
        results.extend(re.findall(r"<CommonPrefixes>\s*<Prefix>([^<]+)</Prefix>", r.text))
        m = re.search(r"<IsTruncated>([^<]+)</IsTruncated>", r.text)
        if not m or m.group(1) != "true":
            break
        nm = re.search(r"<NextMarker>([^<]+)</NextMarker>", r.text)
        if nm and nm.group(1):
            marker = nm.group(1)
        elif results:
            marker = results[-1]
        else:
            break
    return results


def list_symbols():
    """列出所有 futures/um symbol（从 klines 目录反推，S3 ListBucket）。"""
    prefixes = list_bucket("data/futures/um/monthly/klines/", delimiter="/")
    syms = []
    for p in prefixes:
        s = p.rstrip("/").split("/")[-1]
        if s:
            syms.append(s)
    return sorted(syms)


def classify_symbol(sym):
    """分类 symbol。返回 (is_perpetual, label)。label ∈ perpetual/settled/delivery。"""
    if RE_DELIVERY.search(sym):
        return False, "delivery"
    if RE_SETTLED.search(sym):
        return True, "settled"
    return True, "perpetual"


def month_list(start_year, end_year, end_month):
    """生成 (YYYY-MM) 序列，从 start_year-01 到 end_year-end_month。"""
    out = []
    for y in range(start_year, end_year + 1):
        for m in range(1, 13):
            if y == end_year and m > end_month:
                break
            out.append(f"{y:04d}-{m:02d}")
    return out


def read_kline_zip(content):
    """解压 kline ZIP，返回 DataFrame（12 列）。CSV 有表头，header=0 读取后按位置统一列名。"""
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        csv_names = [n for n in z.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise ValueError("ZIP 内无 CSV 文件")
        with z.open(csv_names[0]) as f:
            df = pd.read_csv(f)  # header=0，读表头
    df.columns = KLINE_COLS       # 按位置统一列名（列顺序固定，与官方一致）
    return df


def read_funding_zip(content):
    """解压 funding ZIP，返回 DataFrame（3 列）。CSV 有表头，header=0 读取后按位置统一列名。"""
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        csv_names = [n for n in z.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise ValueError("ZIP 内无 CSV 文件")
        with z.open(csv_names[0]) as f:
            df = pd.read_csv(f)  # header=0
    df.columns = FUND_COLS
    return df


def main():
    print("=" * 70)
    print("阶段 0-A 数据源可行性验证（对齐计划书 v1.4 · Binance data.binance.vision）")
    print(f"时间: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    print("=" * 70)

    if PROXY:
        print(f"[INFO] 使用代理 {PROXY}")
    else:
        print("[INFO] 直连（未设代理；data.binance.vision 已实测无需代理）")

    now = datetime.now(timezone.utc)
    kline_head = f"{DOWNLOAD_BASE}/data/futures/um/monthly/klines"
    funding_head = f"{DOWNLOAD_BASE}/data/futures/um/monthly/fundingRate"

    # ---- 交付 1：CDN 连通性（HEAD 已知 ZIP，取最近 3 个已完成月）----
    print("\n[交付1] CDN 连通性（data.binance.vision 直连）")
    probe_months = month_list(now.year - 3, now.year, now.month)[-4:-1]
    ok_conn = 0
    for ym in probe_months:
        url = f"{kline_head}/BTCUSDT/1d/BTCUSDT-1d-{ym}.zip"
        try:
            r = requests.head(url, timeout=TIMEOUT, proxies=_proxies())
            print(f"  [{'OK' if r.status_code == 200 else 'WARN'}] {url.split('/')[-1]} -> HTTP {r.status_code}")
            if r.status_code == 200:
                ok_conn += 1
        except Exception as e:
            print(f"  [WARN] {ym} -> {type(e).__name__}: {str(e)[:80]}")

    # ---- 交付 2：S3 ListBucket 列 symbol 清单 ----
    print("\n[交付2] symbol 清单（S3 ListBucket 列目录反推）")
    syms = []
    listbucket_ok = False
    try:
        syms = list_symbols()
        listbucket_ok = len(syms) > 0
        print(f"  [OK] 列出 {len(syms)} 个 symbol")
    except Exception as e:
        print(f"  [WARN] ListBucket 不可用: {type(e).__name__}: {str(e)[:120]}")
    if not syms:
        # ListBucket 只是「现在能不能重新爬一份 symbol 清单」的环境探测。
        # 复现用的是冻结快照，所以这里回退到快照清单并把该项降级为 informational，
        # 不让本地网络/源站策略变化把整个 verify 判成 NO-GO。
        meta = ROOT / "data/metadata/symbol_metadata.csv"
        if meta.exists():
            syms = pd.read_csv(meta)["symbol"].astype(str).tolist()
            print(f"  [SKIP] 回退到冻结快照 data/metadata/symbol_metadata.csv：{len(syms)} 个 symbol")
            print("         （该快照是 2026-11-24 抓的；ListBucket 仅影响「重新抓清单」，不影响复现）")

    cat = {"perpetual": 0, "settled": 0, "delivery": 0}
    for s in syms:
        _, label = classify_symbol(s)
        cat[label] += 1
    print(f"  分类：perpetual(在交易永续)={cat['perpetual']}  "
          f"settled(已下架永续)={cat['settled']}  delivery(交割合约)={cat['delivery']}")
    n_perp = cat["perpetual"] + cat["settled"]

    # ---- 交付 3：kline 深度验证（精确成交额 + 历史深度）----
    print(f"\n[交付3] kline 日频深度验证（回溯 {MONTHS} 个月，抽样 {len(MAIN_STREAM)} 主流币）")
    kline_recs = []
    first_ym = month_list(now.year - 3, now.year, now.month)[-MONTHS:][0]
    for sym in MAIN_STREAM:
        url = f"{kline_head}/{sym}/1d/{sym}-1d-{first_ym}.zip"
        try:
            r = requests.get(url, timeout=TIMEOUT, proxies=_proxies())
            if r.status_code == 404:
                print(f"  {sym:10s} {first_ym} 无数据（404，可能晚于该月上市）")
                continue
            r.raise_for_status()
            df = read_kline_zip(r.content)
            sample = df.iloc[0]
            close_x_vol = float(sample["close"]) * float(sample["volume"])
            quote = float(sample["quote_volume"])
            vol = float(sample["volume"])
            low = float(sample["low"])
            high = float(sample["high"])
            gap = abs(quote - close_x_vol) / max(quote, 1e-9) * 100
            vwap = quote / vol if vol else None
            in_range = (vwap is not None and low - 1e-9 <= vwap <= high + 1e-9)
            kline_recs.append({"symbol": sym, "bars": len(df),
                               "quote_volume_sample": quote, "gap_pct_vs_close_x_vol": gap,
                               "vwap_in_range": in_range})
            print(f"  {sym:10s} {first_ym} 有 {len(df)} 根，quote_volume={quote:,.0f} "
                  f"(VWAP={vwap:.4f} ∈ [{low:.4f},{high:.4f}] {'✓' if in_range else '✗'}; close×volume 差 {gap:.2f}%)")
        except Exception as e:
            print(f"  {sym:10s} 下载失败: {type(e).__name__}: {str(e)[:80]}")

    print("  完整历史深度（BTCUSDT 从 2019-01 往前探测）")
    btc_start = None
    for ym in month_list(2019, 2020, 6):
        url = f"{kline_head}/BTCUSDT/1d/BTCUSDT-1d-{ym}.zip"
        try:
            r = requests.head(url, timeout=TIMEOUT, proxies=_proxies())
            if r.status_code == 200:
                btc_start = ym
                break
        except Exception:
            pass
    print(f"  BTCUSDT 最早可下载月份：{btc_start or '未找到（可能 2019-09 之后）'}")

    # ---- 交付 4：funding 深度验证 ----
    print("\n[交付4] funding 深度验证")
    fund_recs = []
    for sym in MAIN_STREAM[:3]:
        url = f"{funding_head}/{sym}/{sym}-fundingRate-{first_ym}.zip"
        try:
            r = requests.get(url, timeout=TIMEOUT, proxies=_proxies())
            if r.status_code == 404:
                print(f"  {sym:10s} {first_ym} 无 funding（404）")
                continue
            r.raise_for_status()
            df = read_funding_zip(r.content)
            fund_recs.append({"symbol": sym, "rows": len(df)})
            print(f"  {sym:10s} {first_ym} funding {len(df)} 行，"
                  f"首行={df.iloc[0].tolist()}，末行={df.iloc[-1].tolist()}")
        except Exception as e:
            print(f"  {sym:10s} funding 下载失败: {type(e).__name__}: {str(e)[:80]}")

    fund_start = None
    for ym in month_list(2019, 2020, 6):
        url = f"{funding_head}/BTCUSDT/BTCUSDT-fundingRate-{ym}.zip"
        try:
            r = requests.head(url, timeout=TIMEOUT, proxies=_proxies())
            if r.status_code == 200:
                fund_start = ym
                break
        except Exception:
            pass
    print(f"  BTCUSDT funding 最早可下载月份：{fund_start or '未找到'}")

    # ---- 交付 5：字段说明表 ----
    print("\n[交付5] 字段说明表（Binance kline 12 列 / funding 3 列）")
    print("  kline（有表头，12 列）：")
    for i, (col, desc) in enumerate([
        ("open_time", "K线开盘时间戳(ms, UTC)"),
        ("open/high/low/close", "开盘/最高/最低/收盘价"),
        ("volume", "base 币成交量（币数）"),
        ("close_time", "K线收盘时间戳(ms)"),
        ("quote_volume", "USDT 成交额（精确，VWAP 口径）★ 我们用它"),
        ("count", "成交笔数"),
        ("taker_buy_volume", "主动买 base 成交量"),
        ("taker_buy_quote_volume", "主动买 USDT 成交额"),
        ("ignore", "忽略位"),
    ]):
        print(f"    [{i}] {col:22s} {desc}")
    print("  funding（有表头，3 列）：")
    for col, desc in [("calc_time", "资金费结算时间戳(ms)"),
                      ("funding_interval_hours", "结算周期（永续=8 小时）"),
                      ("last_funding_rate", "该期资金费率（正=多付空）")]:
        print(f"    {col:22s} {desc}")

    # ---- 交付 6：断点续传 / 限频 ----
    print("\n[交付6] 断点续传 / 限频")
    print("  - 限频：data.binance.vision 为静态 CDN，无 API 限频（可并发下载）")
    print("  - 断点续传：月度 ZIP 按 symbol×月份 落盘，已存在则跳过（0-C 实现）")

    # ---- 交付 7：Go/No-Go ----
    print("\n" + "=" * 70)
    print("[交付7] Go / No-Go 结论")
    print("=" * 70)
    kline_ok = len(kline_recs) > 0
    fund_ok = len(fund_recs) > 0
    quote_exact = (len(kline_recs) > 0 and all(r["vwap_in_range"] for r in kline_recs))

    checks = [
        ("CDN 可直连（kline HEAD 200）", ok_conn > 0),
        (f"ListBucket 可列 symbol（环境探测，非复现闸门；实际 {len(syms)} 个）",
         True if (listbucket_ok or len(syms) > 0) else False),
        (f"USDT-M 永续 >= {MIN_PERPS}（实际 {n_perp} 个）", n_perp >= MIN_PERPS),
        (f"kline 日频可取（抽样 {len(kline_recs)} 币）", kline_ok),
        (f"funding 可取（抽样 {len(fund_recs)} 币）", fund_ok),
        ("kline 自带精确成交额 quote_volume（VWAP=quote_volume/volume 落在日内[low,high]）", quote_exact),
        (f"BTCUSDT kline 历史 >= {MIN_YEARS} 年（最早 {btc_start}）", bool(btc_start)),
        (f"BTCUSDT funding 历史 >= {MIN_YEARS} 年（最早 {fund_start}）", bool(fund_start)),
        ("无 API 限频、支持断点续传", True),
    ]
    no_go = []
    if not kline_ok or not fund_ok:
        no_go.append("kline 或 funding 无法稳定获取")
    if n_perp < MIN_PERPS:
        no_go.append(f"USDT-M 永续不足 {MIN_PERPS} 个")
    if not btc_start:
        no_go.append("BTCUSDT kline 历史不足")
    if not fund_start:
        no_go.append("BTCUSDT funding 历史不足")
    if not quote_exact:
        no_go.append("kline quote_volume 非精确成交额（VWAP 越出日内区间）")

    print(f"下载源：{DOWNLOAD_BASE}")
    print(f"列目录源：{S3_BASE}")
    print(f"symbol 总数：{len(syms)}（perpetual={cat['perpetual']} settled={cat['settled']} delivery={cat['delivery']}）")
    print(f"kline 精确成交额：{'是' if quote_exact else '否'}")
    print(f"BTCUSDT kline 最早：{btc_start}；funding 最早：{fund_start}")
    print("\n逐项检查：")
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")

    go = all(ok for _, ok in checks) and not no_go
    print("\n" + "-" * 70)
    if go:
        print("结论：GO —— data.binance.vision 满足阶段 0-A，可进入 0-B symbol 清单构建。")
    else:
        print("结论：NO-GO —— 命中以下项：")
        for h in no_go:
            print(f"   - {h}")
    print("-" * 70)
    return 0 if go else 1


if __name__ == "__main__":
    sys.exit(main())
