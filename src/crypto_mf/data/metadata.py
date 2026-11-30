#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
0-B 字段查看 + symbol 清单构建 + 合约初始分类（对齐数据字典 v1.4 · Binance 版）
================================================================

阶段 0 五步流水线：API → 字段查看 → 数据下载 → 数据处理 → universe。
本脚本是第 2 步「字段查看」：
    1. 固化字段字典（kline 12 列 / funding 3 列 / metadata 14 列），控制台打印
    2. 靠 S3 ListBucket 列 data/futures/um/monthly/klines/ 目录反推 symbol 清单
    3. 按 symbol 命名后缀做初始分类，落 symbol_metadata.csv（字段对齐数据字典）

分类口径（v1.4）：
    - 结尾 _YYMMDD  → delivery（交割合约，非永续，剔除）
    - 结尾 SETTLED  → settled（已下架永续，★ 纳入，缓解幸存者偏差）
    - 美股代币       → stock（tokenized stock，非 crypto，剔除）
    - 非 USDT 计价  → non_usdt_quote（BUSD/USDC/BTC/U/USD1，剔除）
    - 其余          → perpetual（在交易永续，纳入）

symbol_metadata.csv 字段（14 列，对齐数据字典 §1A）：
    symbol / base_asset / quote_asset / contract_type / market_type /
    onboard_date / delist_date / data_start / data_end /
    status_raw / status_final / source / has_kline / has_funding
    - contract_type=PERPETUAL  market_type=USDT-M  source=Binance
    - status_raw  = perpetual / settled（原始命名分类）
    - status_final = trading / delisted 初始值（按后缀）；精确修正由 0-D 用 data_end 距今>30 天完成
    - data_start / data_end / has_kline / has_funding 留空，由 0-D/0-E 读 data/raw 精确回填

交付：
    1. data/metadata/symbol_metadata.csv    纯 USDT-M 永续（字段对齐数据字典）
    2. data/metadata/excluded_symbols.csv   被剔除合约（delivery/stock/non_usdt_quote）
    3. 控制台打印字段字典 + 分类统计 + 偏差声明 + 0-B Go/No-Go 结论（不写 md）

运行：
    pip install requests pandas
    python scripts/build_symbol_metadata.py
    快速测试：
    python scripts/build_symbol_metadata.py --limit 20
"""

import os
import re
import sys
import argparse

import requests
import pandas as pd

from crypto_mf.paths import DATA_META
from datetime import datetime, timezone

BASE = "https://data.binance.vision"
S3_BASE = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"  # ListBucket 专用（S3 REST API）
PROXY = os.environ.get("PROXY", "")
TIMEOUT = 30
LIST_PREFIX_KLINE = "data/futures/um/monthly/klines/"

OUT_DIR = str(DATA_META)

RE_DELIVERY = re.compile(r"_\d{6}$")   # 交割合约：结尾 _YYMMDD
RE_SETTLED = re.compile(r"SETTLED$")   # 已下架永续：结尾 SETTLED

# 美股代币（tokenized stocks）：symbol 形如 {TICKER}USDT，是股票不是 crypto，必须剔除。
# Binance 股票代币数量有限且固定，显式黑名单最可靠（命名与 crypto 无别，只能靠 ticker 识别）。
STOCK_TOKENS = {
    "AAPL", "ABBV", "AMD", "AMGN", "AMZN", "BABA", "COIN", "DIS", "EIDO", "EWZS",
    "GME", "MELI", "META", "MSFT", "MSTR", "NFLX", "NVDA", "OXY", "PFE", "PYPL",
    "SMR", "TSLA",
}

# symbol_metadata.csv 字段（14 列，对齐数据字典 §1A）
META_COLS = ["symbol", "base_asset", "quote_asset",
             "contract_type", "market_type",
             "onboard_date", "delist_date",
             "data_start", "data_end",
             "status_raw", "status_final", "source",
             "has_kline", "has_funding"]


def log(*a):
    print(*a, flush=True)


def _proxies():
    return {"http": PROXY, "https": PROXY} if PROXY else None


def list_bucket(prefix, delimiter="/"):
    """S3 ListBucket 列目录，返回 CommonPrefixes 列表（分页）。"""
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
    """列出所有 futures/um symbol（从 klines 目录反推）。"""
    prefixes = list_bucket(LIST_PREFIX_KLINE, delimiter="/")
    syms = []
    for p in prefixes:
        s = p.rstrip("/").split("/")[-1]
        if s:
            syms.append(s)
    return sorted(syms)


def quote_asset_of(sym):
    """判断 quote 资产。USDT-M 永续只认 USDT（结尾 USDT 或 USDTSETTLED）。"""
    s = RE_DELIVERY.sub("", sym)
    if s.endswith("USDTSETTLED"):   # 正常 settled：{BASE}USDTSETTLED
        return "USDT"
    if s.endswith("USDT"):          # perpetual：{BASE}USDT
        return "USDT"
    for q in ("USDC", "BUSD", "BTC", "USD1"):
        if s.endswith(q):
            return q
    if s.endswith("U"):             # BTCU / ETHU（U 本位早期命名）
        return "U"
    return None                      # 脏命名（AERGOUSDTSETTLEDSETTLED / ICPUSDT_SETTLED 等）


def classify(sym):
    """返回 (is_perpetual, label)。label ∈ perpetual/settled/delivery/stock/non_usdt_quote。"""
    base = RE_DELIVERY.sub("", sym)
    base = RE_SETTLED.sub("", base)
    if base.endswith("USDT"):
        base = base[:-4]
    if base in STOCK_TOKENS:
        return False, "stock"
    if RE_DELIVERY.search(sym):
        return False, "delivery"
    if quote_asset_of(sym) != "USDT":
        return False, "non_usdt_quote"
    if RE_SETTLED.search(sym):
        return True, "settled"
    return True, "perpetual"


def base_asset_of(sym):
    """从 symbol 提取 base asset。CVCUSDTSETTLED -> CVC；BTCUSDT_260925 -> BTC。"""
    s = RE_DELIVERY.sub("", sym)      # 去 _YYMMDD
    s = RE_SETTLED.sub("", s)         # 去 SETTLED
    if s.endswith("USDT"):
        s = s[:-4]
    return s


def print_field_dictionary():
    """打印数据字典（kline 12 列 / funding 3 列 / metadata 14 列）。"""
    log("\n[字段字典] Binance USDT-M 日频数据字段")
    log("  kline 原始 12 列（有表头，header=0，按位置）：")
    for i, (col, desc, keep) in enumerate([
        ("open_time", "K线开盘时间戳(ms, UTC)", "主键 ts"),
        ("open", "开盘价", "★"),
        ("high", "最高价", "★"),
        ("low", "最低价", "★"),
        ("close", "收盘价", "★"),
        ("volume", "base 币成交量（币数）", "★"),
        ("close_time", "K线收盘时间戳(ms)", "完整性校验"),
        ("quote_volume", "USDT 成交额（精确，VWAP 口径）", "★ universe 用"),
        ("count", "成交笔数", "异常检测"),
        ("taker_buy_volume", "主动买 base 成交量", "v1.1 可选"),
        ("taker_buy_quote_volume", "主动买 USDT 成交额", "v1.1 可选"),
        ("ignore", "忽略位", "可丢"),
    ]):
        log(f"    [{i:2d}] {col:22s} {desc}  ({keep})")
    log("  funding 原始 3 列（有表头）：")
    for col, desc in [("calc_time", "资金费结算时间戳(ms)"),
                      ("funding_interval_hours", "结算周期（8h/4h/1h）"),
                      ("last_funding_rate", "该期资金费率（正=多付空）")]:
        log(f"    {col:22s} {desc}")
    log("  symbol_metadata.csv 14 列（对齐数据字典 §1A）")
    log("    symbol/base_asset/quote_asset/contract_type/market_type/"
        "onboard_date/delist_date/data_start/data_end/"
        "status_raw/status_final/source/has_kline/has_funding")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 个 symbol（0=全部）")
    args = ap.parse_args()

    log("=" * 70)
    log("阶段 0-B 字段查看 + symbol 清单构建 + 初始分类（v1.4 · Binance）")
    log(f"时间: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    log("=" * 70)

    try:
        syms = list_symbols()
    except Exception as e:
        log(f"[FAIL] ListBucket 失败: {type(e).__name__}: {e}")
        return 1

    log(f"\n[1] 列出 futures/um symbol：{len(syms)} 个")
    if args.limit:
        syms = syms[: args.limit]
        log(f"    （--limit 只处理前 {args.limit} 个）")

    meta_rows, excl_rows = [], []
    cnt = {"perpetual": 0, "settled": 0, "delivery": 0, "stock": 0, "non_usdt_quote": 0}
    for sym in syms:
        is_perp, label = classify(sym)
        base = base_asset_of(sym)
        if not is_perp:
            cnt[label] += 1
            if label == "stock":
                detail = "美股代币（tokenized stock），非 crypto，剔除"
            elif label == "delivery":
                detail = "交割合约（_YYMMDD 结尾），非永续，§6.1 剔除"
            else:  # non_usdt_quote
                q = quote_asset_of(sym)
                detail = f"非 USDT 计价（quote={q or '未知'}），非 USDT-M 永续，剔除"
            excl_rows.append({
                "symbol": sym, "base_asset": base,
                "exclude_reason": label, "detail": detail,
            })
            continue
        cnt[label] += 1
        status_final = "delisted" if label == "settled" else "trading"
        meta_rows.append({
            "symbol": sym, "base_asset": base, "quote_asset": "USDT",
            "contract_type": "PERPETUAL", "market_type": "USDT-M",
            "onboard_date": "", "delist_date": "",
            "data_start": "", "data_end": "",
            "status_raw": label, "status_final": status_final, "source": "Binance",
            "has_kline": "", "has_funding": "",
        })

    os.makedirs(OUT_DIR, exist_ok=True)
    pd.DataFrame(meta_rows, columns=META_COLS).to_csv(
        os.path.join(OUT_DIR, "symbol_metadata.csv"), index=False)
    excl_cols = ["symbol", "base_asset", "exclude_reason", "detail"]
    pd.DataFrame(excl_rows, columns=excl_cols).to_csv(
        os.path.join(OUT_DIR, "excluded_symbols.csv"), index=False)

    n_perp = cnt["perpetual"] + cnt["settled"]
    log(f"\n[2] 分类结果：perpetual={cnt['perpetual']}  settled={cnt['settled']}  delivery={cnt['delivery']}  stock={cnt['stock']}  non_usdt_quote={cnt['non_usdt_quote']}")
    log(f"     纳入 crypto 永续（含已下架 settled，纯 USDT-M）：{n_perp} 个")
    log(f"     已写 symbol_metadata.csv（{len(meta_rows)} 行 × {len(META_COLS)} 列）/ excluded_symbols.csv（{len(excl_rows)} 行）")

    log("\n[3] 分类汇总")
    log("| 类别 | 数量 | 处理 |")
    log("|---|---|---|")
    log(f"| perpetual（在交易永续，USDT 计价） | {cnt['perpetual']} | 纳入 |")
    log(f"| settled（已下架永续，USDTSETTLED 后缀） | {cnt['settled']} | ★ 纳入（缓解幸存者偏差） |")
    log(f"| delivery（交割合约，_YYMMDD） | {cnt['delivery']} | 剔除（非永续） |")
    log(f"| stock（美股代币，tokenized stock） | {cnt['stock']} | 剔除（非 crypto） |")
    log(f"| non_usdt_quote（BUSD/USDC/BTC/U/USD1 等非 USDT 计价） | {cnt['non_usdt_quote']} | 剔除（非 USDT-M） |")

    print_field_dictionary()

    log("\n偏差声明：极早期（2019-09 前）已下架且历史文件被清理的合约可能缺失，已大幅缓解；"
        "status_final 的精确 trading/delisted 判定由 0-D 用 data_end 距今>30 天二次修正，防前视。")

    log("\n" + "=" * 70)
    log("0-B Go / No-Go 结论")
    log("=" * 70)
    pure = all(r["quote_asset"] == "USDT" for r in meta_rows)
    checks = [
        ("可构造 symbol_metadata.csv（字段对齐数据字典 14 列）", n_perp > 0),
        ("USDT-M 永续 >= 15", n_perp >= 15),
        ("已下架合约（settled）可获取（缓解幸存者偏差）", cnt["settled"] > 0),
        ("USDT-M 纯净（所有纳入 symbol quote_asset=USDT）", pure),
        ("contract_type 全部 PERPETUAL（delivery 已剔除）", all(r["contract_type"] == "PERPETUAL" for r in meta_rows)),
    ]
    for name, ok in checks:
        log(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    go = all(c for _, c in checks)
    log("结论：" + ("GO —— 进入 0-C 数据下载" if go else "NO-GO —— 命中 FAIL"))
    return 0 if go else 1


if __name__ == "__main__":
    sys.exit(main())
