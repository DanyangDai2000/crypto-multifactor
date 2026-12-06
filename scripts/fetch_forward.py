#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""下载某一月的 Binance 月度归档，供前向评估使用。

    PYTHONPATH=src .venv/bin/python scripts/fetch_forward.py --month 2026-12

只下「上一个月月末确定的池」里的币，避免把 900 个合约全抓一遍。
文件落在 data/forward/（不进冻结清单，也不进 git）。
"""

from __future__ import annotations

import argparse
import io
import subprocess
import zipfile
from pathlib import Path

import pandas as pd

from crypto_mf.paths import ROOT

BASE = "https://data.binance.vision/data/futures/um/monthly"
UA = "Mozilla/5.0"


def pool_for(month: str) -> list:
    uni = pd.read_csv(ROOT / "artifacts" / "stage0_data" / "universe" / "monthly_universe.csv")
    m = uni[(uni["month"] == month) & (uni["universe_flag"] == 1)]
    return sorted(m["symbol"].unique())


def grab(url: str, dest: Path) -> bool:
    if dest.exists():
        return True
    z = subprocess.run(["curl", "-sL", "--max-time", "60", "-A", UA, url], capture_output=True)
    if z.returncode != 0 or len(z.stdout) < 100:
        return False
    try:
        with zipfile.ZipFile(io.BytesIO(z.stdout)) as zf:
            dest.write_text(zf.read(zf.namelist()[0]).decode("utf-8", errors="replace"), encoding="utf-8")
    except Exception:
        return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--month", required=True, help="归档月份，如 2026-12")
    ap.add_argument("--pool-month", default=None, help="用哪个月的池，默认同 --month")
    args = ap.parse_args()

    pool = pool_for(args.pool_month or args.month)
    if not pool:
        raise SystemExit(f"{args.month} 没有池记录：先跑 forward_eval 让池落盘，或指定 --pool-month")
    print(f"{args.month}：{len(pool)} 个币")

    kdir = ROOT / "data" / "forward" / "klines"
    fdir = ROOT / "data" / "forward" / "funding"
    kdir.mkdir(parents=True, exist_ok=True)
    fdir.mkdir(parents=True, exist_ok=True)

    ok = 0
    for s in pool:
        a = grab(f"{BASE}/klines/{s}/1d/{s}-1d-{args.month}.zip", kdir / f"{s}.csv")
        b = grab(f"{BASE}/fundingRate/{s}/{s}-fundingRate-{args.month}.zip", fdir / f"{s}.csv")
        ok += int(a) + int(b)
    print(f"完成 {ok}/{2 * len(pool)}；然后跑 scripts/forward_eval.py")


if __name__ == "__main__":
    main()
