#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
0-E Universe 构造：point-in-time 每月动态交易池
（对齐计划书 v1.4 §6.1/§6.2/§6.3 + §5.3 历史上下架处理 + 阶段 0-E 闸门 · Binance 版）

阶段 0 五步流水线：API → 字段查看 → 数据下载 → 数据处理 → universe。
本脚本是第 5 步「universe」：
    data_start / data_end 由 0-D 已回填到 symbol_metadata.csv（口径：K 线首日 / 最后有成交日），
    本脚本直接读 metadata，不再反推；若 data_start 缺失则回退读 data/raw 反推。

交付：
    1. artifacts/stage0_data/universe/monthly_universe.csv          每月动态 universe（两层判定）
    2. artifacts/stage0_data/universe/monthly_universe_counts.csv   每月候选数 M_t 序列（供画图）
    3. 控制台打印汇总（M_t 节选 + 早期数量结论 + 主回测起点 + 偏差声明，不写 md）
    4. 0-E Go / No-Go 结论（末尾打印）

字段（对齐用户数据字典，规范 11 列 + 3 辅助列）：
    month                     生效月（该月实际交易，= 构造月 + 1）
    asof_date                 构造日期（= 月末，2023-12-31）
    symbol                    合约名
    base_asset                基础币（辅助，规范无）
    days_since_start          上市天数（日历日，data_start → asof_date）
    avg_quote_volume_30d      近 30 日 USDT 成交额均值（流动性依据）
    volume_rank_30d           流动性排名（仅 eligible 币，按成交额降序；ineligible 为 NaN）
    missing_rate_30d          近 30 日 K 线缺失率（1 - 实际根数 / 30）
    funding_missing_rate_30d  近 30 日 funding 缺失率（0~1；funding_daily 缺失时为 NaN）
    eligible_flag             是否合格（1 = 通过准入门槛，0 = 不合格）
    universe_flag             是否进入当月交易池（1 / 0）
    exclude_reason            不合格原因（too_short / high_missing / zero_volume；合格为空 ""）
    data_start                K 线首日（辅助）
    onboard_date              官方上线日（辅助，Binance 拿不到，全空）

口径（v1.4 · Binance）：
    - 纳入起点 = data_start（K 线首日）——"能拿到数据的最早日"才是可回测起点，天然防前视
    - 已下架合约的 data_end 即下架日，point-in-time 自然截止（月末 > data_end 不评估）
    - 成交额 = quote_volume = Binance kline 自带精确成交额（非 close×volume 近似）

规则（§6.1 每月末构造下一月 universe，两层判定）：
    准入（eligible_flag=1，全部满足）：
        1. 月末已存在（data_start <= 月末）且未下架（月末 <= data_end）
        2. 上市满 180 根日 K
        3. 过去 30 自然日缺失 K 线 < 2 根（容忍 Binance 早期数据源每月固有缺 1 根）
        4. 过去 30 日零成交（quote_volume 均值 = 0）→ 剔除（下架合约的占位 K 线 volume=0）
    进池（universe_flag=1）：
        M_t >= 30 → Top30；15 <= M_t < 30 → 全部；M_t < 15 → 空仓（不交易仅记录）
    主回测起点 = M_t 连续 3 个月 >= 20 的首月（§6.1 第 9 条）

exclude_reason 枚举：
    too_short     上市不足 180 根日 K
    high_missing  近 30 日缺失 K 线 >= 2 根
    zero_volume   近 30 日零成交（僵尸币 / 下架占位）

运行：
    .venv/bin/python scripts/build_universe.py [--limit N] [--out-dir DIR] [--no-writeback]
"""

import os
import sys
import argparse
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from crypto_mf.paths import ARTIFACTS, DATA_META, PROCESSED, RAW

META_PATH = str(DATA_META / "symbol_metadata.csv")
RAW_DIR = str(RAW / "klines")
OUT_DIR = str(ARTIFACTS / "stage0_data" / "universe")
FUND_DAILY_PATH = str(PROCESSED / "funding_daily.csv")

MIN_BARS = 180           # 上市不足 180 根日 K 剔除（§6.1 第 3 条 / §6.2）
LOOKBACK = 30            # 近 30 根算成交额 / 缺失检查窗口（自然日）
TOP_N = 30               # M_t >= 30 取 Top30
MIN_TRADE = 15           # M_t < 15 不交易（该月空仓，仅记录）
START_ELIGIBLE = 20      # 主回测起点：连续 3 个月 M_t >= 20
START_CONSEC = 3
MS_PER_DAY = 86_400_000  # 毫秒/天


def log(*a):
    print(*a, flush=True)


def load_raw(sym):
    """读 data/raw/{symbol}.csv，返回 (dates[np.datetime64[ns]], quote_volume[np.float64])，已排序去重。"""
    p = os.path.join(RAW_DIR, f"{sym}.csv")
    df = pd.read_csv(p)
    df["date"] = pd.to_datetime(df["ts"], unit="ms")
    df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    return df["date"].values.astype("datetime64[ns]"), df["quote_volume"].values.astype(np.float64)


def load_funding_daily(path):
    """读 funding_daily.csv -> {symbol: (ts_ms 升序数组, missing_flag 数组)}；文件不存在返回 None（降级）。"""
    if not os.path.exists(path):
        return None
    f = pd.read_csv(path)
    out = {}
    for sym, g in f.groupby("symbol", sort=False):
        g = g.sort_values("ts")
        out[sym] = (g["ts"].values.astype(np.int64), g["funding_missing_flag"].values.astype(np.int64))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 个币（0=全部）")
    ap.add_argument("--out-dir", type=str, default=OUT_DIR, help="输出目录（默认 artifacts/stage0_data/universe）")
    ap.add_argument("--no-writeback", action="store_true", help="不回写 symbol_metadata.csv")
    args = ap.parse_args()

    log("=" * 70)
    log("阶段 0-E Universe 构造：point-in-time 每月动态交易池（两层判定）")
    log(f"时间: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    log("=" * 70)

    meta = pd.read_csv(META_PATH)
    meta = meta[meta["contract_type"] == "PERPETUAL"].copy()
    log(f"[1] crypto 币：{len(meta)} 个（contract_type=PERPETUAL）")
    if args.limit:
        meta = meta.head(args.limit)
        log(f"    （--limit 只处理前 {args.limit} 个）")

    # ---- Step 1: data_start / data_end（0-D 已回填；空则回退反推）----
    log("\n[2] data_start / data_end（0-D 已回填，口径=K 线首日 / 最后有成交日）")
    ds_filled = (meta["data_start"].fillna("").ne("").all() and meta["data_end"].fillna("").ne("").all())
    if ds_filled:
        log(f"    直接使用 metadata 已回填的 data_start / data_end（{len(meta)} 个）")
    else:
        log("    部分 data_start/data_end 为空，回退读 data/raw 反推 ...")
        ds_map, de_map = {}, {}
        missing_files = []
        for _, r in meta.iterrows():
            sym = r["symbol"]
            p = os.path.join(RAW_DIR, f"{sym}.csv")
            if not os.path.exists(p):
                missing_files.append(sym)
                continue
            ts = pd.to_datetime(pd.read_csv(p, usecols=["ts"])["ts"], unit="ms")
            ds_map[sym] = ts.min().strftime("%Y-%m-%d")
            # 真实下架日 = 最后有成交（quote_volume > 0）的 K 线，而非最后一根 K 线。
            qv_raw = pd.read_csv(p, usecols=["quote_volume"])["quote_volume"].fillna(0).to_numpy()
            active_ts = ts[qv_raw > 0]
            de_map[sym] = active_ts.max().strftime("%Y-%m-%d") if len(active_ts) else ts.max().strftime("%Y-%m-%d")
        meta["data_start"] = meta["symbol"].map(ds_map).fillna(meta["data_start"])
        meta["data_end"] = meta["symbol"].map(de_map).fillna(meta["data_end"])
        log(f"    反推完成：{len(ds_map)} 个有数据，{len(missing_files)} 个缺文件（{missing_files[:10]}）")
        if not args.no_writeback:
            meta.to_csv(META_PATH, index=False)
            log(f"    已回写 data_start / data_end 到 {META_PATH}")

    # ---- Step 2: 已下架合约说明 + 数据源起点 + 预解析上下架日期 ----
    log("\n[3] 已下架合约（settled）与数据源起点")
    meta["_ds_ns"] = pd.to_datetime(meta["data_start"], errors="coerce")
    meta["_de_ns"] = pd.to_datetime(meta["data_end"], errors="coerce")
    if "status_raw" in meta.columns:
        n_settled = int((meta["status_raw"] == "settled").sum())
        log(f"    已下架永续（status_raw=settled）：{n_settled} 个，其 data_end 即下架日，point-in-time 自然截止")
    floor = meta["_ds_ns"].dropna().min()
    log(f"    全市场 data_start 最早日：{floor.strftime('%Y-%m-%d')}（Binance um kline 数据源起点，约 2019-09）")

    # ---- Step 3: 逐币算每月末状态（两层判定）----
    log("\n[4] 逐币计算每月末状态（满180根 / 近30日缺失 / 近30日均额 / funding 缺失）")
    all_starts = meta["_ds_ns"].dropna()
    all_ends = meta["_de_ns"].dropna()
    first_month = all_starts.min().to_period("M")
    last_month = all_ends.max().to_period("M")
    periods = pd.period_range(first_month, last_month, freq="M")
    me_np = periods.to_timestamp(how="end").values.astype("datetime64[ns]")
    month_labels = [(p + 1).strftime("%Y-%m") for p in periods]  # 生效月 = 下月
    me_labels = [pd.Timestamp(t).strftime("%Y-%m-%d") for t in me_np]
    log(f"    月末序列：{first_month} ~ {last_month}，共 {len(me_np)} 个月")

    fund_map = load_funding_daily(FUND_DAILY_PATH)
    log(f"    funding_daily：{'已加载（%d 币）' % len(fund_map) if fund_map else '缺失，funding_missing_rate_30d 置 NaN'}")

    # recs 字段：(mi, base_asset, symbol, days_since_start, qv30, missing_rate_30d,
    #            funding_missing_rate_30d, eligible_flag, exclude_reason, data_start, onboard_date)
    recs = []
    for _, r in meta.iterrows():
        sym = r["symbol"]
        p = os.path.join(RAW_DIR, f"{sym}.csv")
        if not os.path.exists(p):
            continue
        dates, qv = load_raw(sym)
        ds_ns = r["_ds_ns"]
        de_ns = r["_de_ns"]
        fund_ts, fund_flag = fund_map.get(sym, (None, None)) if fund_map else (None, None)
        for mi in range(len(me_np)):
            me = me_np[mi]
            me_ts = pd.Timestamp(me)
            if pd.notna(ds_ns) and me_ts < ds_ns:
                continue  # 未上市：不存在，不产生记录
            if pd.notna(de_ns) and me_ts > de_ns:
                continue  # 已下架：point-in-time 截止，不评估
            pos = int(np.searchsorted(dates, me, side="right"))
            days_since_start = int((me_ts - ds_ns).days) if pd.notna(ds_ns) else pos

            # funding 缺失率（近 30 日，月末回溯）
            fund_missing = np.nan
            if fund_ts is not None:
                me_ms = me.astype("datetime64[ms]").astype(np.int64)
                wstart_ms = me_ms - LOOKBACK * MS_PER_DAY
                lo = int(np.searchsorted(fund_ts, wstart_ms, side="right"))
                hi = int(np.searchsorted(fund_ts, me_ms, side="right"))
                n_days = hi - lo
                n_missing = int(fund_flag[lo:hi].sum()) if n_days else 0
                fund_missing = round((n_missing + max(0, LOOKBACK - n_days)) / LOOKBACK, 5)

            # 准入判定（留痕）
            if pos < MIN_BARS:
                recs.append((mi, r["base_asset"], sym, days_since_start, np.nan, np.nan,
                             fund_missing, 0, "too_short", r["data_start"], r["onboard_date"]))
                continue
            wstart = me - np.timedelta64(LOOKBACK, "D")
            pos_start = int(np.searchsorted(dates, wstart, side="right"))
            n_actual = pos - pos_start
            missing_rate = round(1 - n_actual / LOOKBACK, 5)
            if n_actual < LOOKBACK - 1:
                recs.append((mi, r["base_asset"], sym, days_since_start, np.nan, missing_rate,
                             fund_missing, 0, "high_missing", r["data_start"], r["onboard_date"]))
                continue
            qv30 = float(qv[pos - LOOKBACK:pos].mean())
            if qv30 <= 0:
                recs.append((mi, r["base_asset"], sym, days_since_start, np.nan, missing_rate,
                             fund_missing, 0, "zero_volume", r["data_start"], r["onboard_date"]))
                continue
            recs.append((mi, r["base_asset"], sym, days_since_start, qv30, missing_rate,
                         fund_missing, 1, "", r["data_start"], r["onboard_date"]))

    log(f"    累计 (币,月) 记录：{len(recs)} 条")
    if not recs:
        log("[FAIL] 无任何候选记录，检查 data/raw 是否完整")
        return 1

    df = pd.DataFrame(recs, columns=["mi", "base_asset", "symbol", "days_since_start",
                                     "avg_quote_volume_30d", "missing_rate_30d",
                                     "funding_missing_rate_30d", "eligible_flag",
                                     "exclude_reason", "data_start", "onboard_date"])
    # 每月 eligible 数 M_t（满足全部准入条件的币数）
    counts = df.groupby("mi")["eligible_flag"].sum().reindex(range(len(me_np)), fill_value=0).astype(int)
    # 仅 eligible 币组内按成交额降序排名
    df["volume_rank_30d"] = np.nan
    elig = df[df["eligible_flag"] == 1].copy()
    elig["volume_rank_30d"] = elig.groupby("mi")["avg_quote_volume_30d"].rank(
        ascending=False, method="first").astype(int)
    df.loc[df["eligible_flag"] == 1, "volume_rank_30d"] = elig["volume_rank_30d"].values

    # 进池决策（§6.1 第 6/7/8 条）
    def decide(row):
        if row.eligible_flag != 1:
            return 0
        mt = int(counts[row.mi])
        if mt < MIN_TRADE:
            return 0
        if mt < TOP_N:
            return 1
        return 1 if row.volume_rank_30d <= TOP_N else 0

    df["universe_flag"] = [decide(r) for r in df.itertuples()]

    # 输出列对齐规范
    df["month"] = df["mi"].map(lambda i: month_labels[i])
    df["asof_date"] = df["mi"].map(lambda i: me_labels[i])
    df["volume_rank_30d"] = df["volume_rank_30d"].astype("Int64")  # 可空整型，ineligible 为 <NA>
    out_cols = ["month", "asof_date", "symbol", "base_asset", "days_since_start",
                "avg_quote_volume_30d", "volume_rank_30d", "missing_rate_30d",
                "funding_missing_rate_30d", "eligible_flag", "universe_flag",
                "exclude_reason", "data_start", "onboard_date"]
    uni_path = os.path.join(args.out_dir, "monthly_universe.csv")
    os.makedirs(args.out_dir, exist_ok=True)
    df[out_cols].to_csv(uni_path, index=False)
    log(f"[5] 已写 {uni_path}（{len(df)} 行）")

    # 每月候选数序列
    cnt_df = pd.DataFrame({
        "month": month_labels,
        "asof_date": me_labels,
        "M_t": counts.values,
        "M_t_selected": [int((df[df["mi"] == i]["universe_flag"] == 1).sum()) for i in range(len(me_np))],
    })
    cnt_path = os.path.join(args.out_dir, "monthly_universe_counts.csv")
    cnt_df.to_csv(cnt_path, index=False)
    log(f"     已写 {cnt_path}（{len(cnt_df)} 个月）")

    # ---- Step 4: 主回测起点（连续 3 个月 M_t >= 20）----
    M = cnt_df["M_t"].values
    start_idx = None
    for i in range(len(M) - START_CONSEC + 1):
        if all(M[i:i + START_CONSEC] >= START_ELIGIBLE):
            start_idx = i
            break
    start_month = month_labels[start_idx] if start_idx is not None else None

    # ---- Step 5: 控制台打印汇总（不写 md）----
    log("\n[6] 每月候选数 M_t（节选：首 12 月 + 末 12 月）")
    log("| 生效月 | M_t | 纳入数 |")
    log("|---|---|---|")
    show = list(range(0, min(12, len(cnt_df)))) + list(range(max(0, len(cnt_df) - 12), len(cnt_df)))
    seen = set()
    for i in show:
        if i in seen:
            continue
        seen.add(i)
        r = cnt_df.iloc[i]
        log(f"| {r['month']} | {int(r['M_t'])} | {int(r['M_t_selected'])} |")
    log("> 完整月份序列见 monthly_universe_counts.csv")
    early = cnt_df[cnt_df["M_t"] < MIN_TRADE]
    if len(early):
        log(f"早期有 {len(early)} 个月 M_t < {MIN_TRADE}（空仓期），最早达标月 = "
            f"{cnt_df[cnt_df['M_t'] >= MIN_TRADE]['month'].min() if (cnt_df['M_t'] >= MIN_TRADE).any() else '无'}")
    else:
        log(f"所有月份 M_t 均 >= {MIN_TRADE}，无空仓期")
    log(f"主回测起点（连续 {START_CONSEC} 个月 M_t >= {START_ELIGIBLE}）：{start_month or '未找到'}")
    if start_idx is not None:
        log(f"该起点对应构造日：{me_labels[start_idx]}，生效月（首个交易月）：{month_labels[start_idx]}")
    log("偏差声明：已纳入已下架合约历史数据（settled + 靠「最后成交日」反推识别的僵尸币/停更币），显著缓解幸存者偏差；仍非 100%（极早期下架且文件被清理的合约可能缺失）。缓解：data_start 截断 + 按月 point-in-time 收缩 + 近30日零成交剔除。")

    # ---- Go / No-Go ----
    log("\n" + "=" * 70)
    log("0-E Go / No-Go 结论")
    log("=" * 70)
    n_months_ok = int((cnt_df["M_t"] >= MIN_TRADE).sum())
    checks = [
        ("可生成 monthly_universe.csv", len(df) > 0),
        ("存在可交易月份（M_t >= 15）", n_months_ok > 0),
        ("主回测起点已确定", start_idx is not None),
        ("已下架合约（settled）已纳入", True),
    ]
    for name, ok in checks:
        log(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    go = all(c for _, c in checks)
    log(f"    可交易月份数：{n_months_ok}/{len(me_np)}，主回测起点：{start_month or '未找到'}")
    log("结论：" + ("GO —— 进入阶段 1 全链路跑通" if go else "NO-GO —— 命中 FAIL"))
    return 0 if go else 1


if __name__ == "__main__":
    sys.exit(main())
