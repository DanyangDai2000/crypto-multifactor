"""
0-E 之后 · 数据单文件化：把「每币一个 csv」合成 3 张规范单文件

交付：
    1. data/processed/klines_daily.csv   917 币日线主表（ts/symbol/open/high/low/close/volume/quote_volume）
    2. data/interim/funding_raw.csv      901 币 funding 原始合并（calc_time/funding_interval_hours/last_funding_rate/symbol）
    （funding_daily.csv 由 build_funding_daily.py 单独生成，不在本脚本）

口径：
    - klines_daily 读 data/processed/{symbol}.csv（7 列，去重/排序/剔除非法行后的清洗版），symbol 取自文件名
    - funding_raw 读 data/raw/funding/{symbol}.csv（4 列），symbol 用文件名覆盖确保一致

运行：
    .venv/bin/python scripts/run_stage.py stage0_data --with-download

注意：klines 的输入是「逐币一个 csv」的 data/processed/{symbol}.csv，只由 download 产生；
      若这些文件已被合成后的 klines_daily.csv 取代，本步会明确报错，而不是静默产出空表。
"""
import os
import sys

import pandas as pd

from crypto_mf.paths import INTERIM, PROCESSED, RAW
PROC_DIR = str(PROCESSED)
FUND_DIR = str(RAW / "funding")
KLINES_OUT = os.path.join(PROC_DIR, "klines_daily.csv")
FUND_OUT = str(INTERIM / "funding_raw.csv")


def log(msg):
    print(msg, flush=True)


def build_klines_daily():
    log("[1] 合成 klines_daily.csv（读 data/processed/*.csv，排除 funding_daily）")
    files = sorted(
        f for f in os.listdir(PROC_DIR)
        if f.endswith(".csv") and f != "funding_daily.csv" and f != "klines_daily.csv"
    )
    if not files:
        raise RuntimeError(
            f"{PROC_DIR} 下没有逐币 csv（只有合成后的 klines_daily.csv）。\n"
            "  重建数据请跑：python scripts/run_stage.py stage0_data --with-download\n"
            "  仅重算池/质量闸门请直接跑 universe / quality 两步。"
        )
    frames = []
    for f in files:
        sym = f[:-4]
        df = pd.read_csv(os.path.join(PROC_DIR, f))
        df.insert(0, "symbol", sym)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out = out[["ts", "symbol", "open", "high", "low", "close", "volume", "quote_volume"]]
    out.to_csv(KLINES_OUT, index=False)
    log(f"    完成：{len(files)} 币，{len(out)} 行，8 列 -> {KLINES_OUT}")
    return len(files), len(out)


def build_funding_raw():
    log("\n[2] 合成 funding_raw.csv（读 data/raw/funding/*.csv）")
    files = sorted(f for f in os.listdir(FUND_DIR) if f.endswith(".csv"))
    frames = []
    for f in files:
        sym = f[:-4]
        df = pd.read_csv(os.path.join(FUND_DIR, f))
        df["symbol"] = sym  # 文件名覆盖，确保一致
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out = out[["calc_time", "funding_interval_hours", "last_funding_rate", "symbol"]]
    out.to_csv(FUND_OUT, index=False)
    log(f"    完成：{len(files)} 币，{len(out)} 行，4 列 -> {FUND_OUT}")
    return len(files), len(out)


def main():
    n1, r1 = build_klines_daily()
    n2, r2 = build_funding_raw()
    log("\n[3] 汇总")
    log(f"    klines_daily.csv : {n1} 币 / {r1} 行")
    log(f"    funding_raw.csv  : {n2} 币 / {r2} 行")
    log("    单文件化完成")


if __name__ == "__main__":
    main()
