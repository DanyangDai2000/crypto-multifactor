"""
0-D 质量闸门 / 0-E 前置：Funding 日频聚合表 funding_daily.csv
（对齐用户数据字典：一行一个 symbol × 一天）

交付：
    data/processed/funding_daily.csv

字段（7 列）：
    ts                     当日 UTC 00:00 毫秒时间戳（与 K 线 processed.ts 对齐）
    symbol                 合约名
    funding_sum_1d         当日 last_funding_rate 求和（正=多付空）
    funding_count          当日实际结算条数
    funding_interval_mode  当日主要结算间隔（众数，8/4/1）
    funding_missing_flag   当日应结算次数未凑齐 = 1（该 symbol 首末日除外）
    funding_z_30d          funding_sum_1d 的 30 日滚动 z-score

口径：
    - 读 data/raw/funding/{symbol}.csv（4 列，calc_time 毫秒）
    - 按 UTC 日界归日（与 K 线日频一致，funding 结算时刻落在 00/08/16 UTC）
    - expected = 24 / interval_mode（8h→3，4h→6，1h→24）
    - 首末日天然不完整（上市/下架截断），不判缺失
    - z_30d：rolling 30 天，样本 < 30 天或 30 日标准差为 0 时为 NaN

运行：
    .venv/bin/python scripts/build_funding_daily.py
"""

import os
import numpy as np
import pandas as pd

from crypto_mf.paths import PROCESSED, RAW

RAW_FUND_DIR = str(RAW / "funding")
OUT_PATH = str(PROCESSED / "funding_daily.csv")


def main():
    files = sorted([f for f in os.listdir(RAW_FUND_DIR) if f.endswith(".csv")])
    print(f"[1] funding 原始文件：{len(files)} 个")

    frames = []
    for f in files:
        sym = f[:-4]
        df = pd.read_csv(os.path.join(RAW_FUND_DIR, f))
        if df.empty:
            continue
        df["date"] = pd.to_datetime(df["calc_time"], unit="ms").dt.floor("D")
        g = (
            df.groupby("date")
            .agg(
                funding_sum_1d=("last_funding_rate", "sum"),
                funding_count=("last_funding_rate", "count"),
                funding_interval_mode=(
                    "funding_interval_hours",
                    lambda s: s.mode().iloc[0] if not s.mode().empty else int(s.iloc[0]),
                ),
            )
            .reset_index()
        )
        g["symbol"] = sym
        frames.append(g)

    if not frames:
        print("[!] 无 funding 文件，退出")
        return

    daily = pd.concat(frames, ignore_index=True)

    # 应结算次数
    daily["_expected"] = (24.0 / daily["funding_interval_mode"]).astype(int)
    # 首末日（上市/下架截断）不判缺失
    first = daily.groupby("symbol")["date"].transform("min")
    last = daily.groupby("symbol")["date"].transform("max")
    is_edge = (daily["date"] == first) | (daily["date"] == last)
    daily["funding_missing_flag"] = np.where(
        (~is_edge) & (daily["funding_count"] < daily["_expected"]), 1, 0
    )

    # 30 日滚动 z-score
    daily = daily.sort_values(["symbol", "date"]).reset_index(drop=True)

    def z30(s):
        m = s.rolling(30, min_periods=30).mean()
        sd = s.rolling(30, min_periods=30).std(ddof=0)
        sd = sd.replace(0, np.nan)
        return (s - m) / sd

    daily["funding_z_30d"] = daily.groupby("symbol")["funding_sum_1d"].transform(z30)

    # ts = 当日 UTC 00:00 毫秒（date 是 datetime64[ns] -> ns -> ms）
    daily["ts"] = (daily["date"].astype("int64") // 10**6).astype("int64")

    out = daily[
        [
            "ts",
            "symbol",
            "funding_sum_1d",
            "funding_count",
            "funding_interval_mode",
            "funding_missing_flag",
            "funding_z_30d",
        ]
    ].sort_values(["ts", "symbol"]).reset_index(drop=True)

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    out.to_csv(OUT_PATH, index=False)

    t0 = pd.to_datetime(out["ts"], unit="ms").min().date()
    t1 = pd.to_datetime(out["ts"], unit="ms").max().date()
    print(f"[2] 产出 {OUT_PATH}：{len(out)} 行，{out['symbol'].nunique()} 币")
    print(f"    日期范围：{t0} ~ {t1}")
    print(f"    missing_flag=1 的行数：{int(out['funding_missing_flag'].sum())}")
    print(f"    z_30d 有效（非 NaN）行数：{int(out['funding_z_30d'].notna().sum())}")


if __name__ == "__main__":
    main()
