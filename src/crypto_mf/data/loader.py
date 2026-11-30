"""1-A 数据装载层（阶段 1 最小闭环）。

读三个已处理的数据文件，提供 point-in-time 取数接口：
- klines_daily.csv    : ts(ms,UTC) / symbol / open / high / low / close / volume / quote_volume
- funding_daily.csv   : ts / symbol / funding_sum_1d / funding_count / funding_interval_mode / funding_missing_flag / funding_z_30d
- monthly_universe.csv: month(生效月) / asof_date(构造日=月末) / symbol / ... / universe_flag

口径（README v1.3）：
- universe 月频确定（每月末构造下一月池），池内日频算因子、日频调仓。
- month 是「生效月」；asof_date 是构造日（月末）。t 日所属生效月 = str(t.to_period("M"))。
"""

import sys
from pathlib import Path
from typing import Optional

import pandas as pd


from crypto_mf import config as cfg

from crypto_mf.paths import ARTIFACTS, PROCESSED

KLINES_PATH = PROCESSED / "klines_daily.csv"
FUNDING_PATH = PROCESSED / "funding_daily.csv"
UNIVERSE_PATH = ARTIFACTS / "stage0_data" / "universe" / "monthly_universe.csv"

_cache: dict = {}


def load_klines() -> pd.DataFrame:
    """日频 K 线长表：date(UTC) / symbol / open / high / low / close / volume / quote_volume。"""
    if "klines" not in _cache:
        df = pd.read_csv(KLINES_PATH)
        df["date"] = pd.to_datetime(df["ts"], unit="ms")
        df = df[["date", "symbol", "open", "high", "low", "close", "volume", "quote_volume"]]
        df = df.drop_duplicates(subset=["date", "symbol"]).sort_values(["symbol", "date"]).reset_index(drop=True)
        _cache["klines"] = df
    return _cache["klines"]


def load_funding_daily() -> pd.DataFrame:
    """日频 funding 长表：date / symbol / funding_sum_1d / ..."""
    if "funding" not in _cache:
        df = pd.read_csv(FUNDING_PATH)
        df["date"] = pd.to_datetime(df["ts"], unit="ms")
        df = df[["date", "symbol", "funding_sum_1d", "funding_count",
                 "funding_interval_mode", "funding_missing_flag", "funding_z_30d"]]
        df = df.drop_duplicates(subset=["date", "symbol"]).sort_values(["symbol", "date"]).reset_index(drop=True)
        _cache["funding"] = df
    return _cache["funding"]


def load_universe() -> pd.DataFrame:
    """monthly_universe 全表（asof_date 已转 datetime）。"""
    if "universe" not in _cache:
        df = pd.read_csv(UNIVERSE_PATH)
        df["asof_date"] = pd.to_datetime(df["asof_date"])
        _cache["universe"] = df
    return _cache["universe"]


def universe_by_month() -> dict:
    """生效月(month, 'YYYY-MM') -> set(symbol)，仅 universe_flag=1（真正纳入池的币）。"""
    uni = load_universe()
    pool = uni[uni["universe_flag"] == 1]
    return {str(m): set(g["symbol"]) for m, g in pool.groupby("month")}


def trading_dates(start: Optional[str] = None, end: Optional[str] = None) -> pd.DatetimeIndex:
    """klines 里唯一的交易日（UTC），从 start（含）起；start 默认取 config.START。"""
    start = start or cfg.START
    kl = load_klines()
    dates = pd.DatetimeIndex(sorted(kl["date"].unique()))
    dates = dates[dates >= pd.Timestamp(start)]
    if end is not None:
        dates = dates[dates <= pd.Timestamp(end)]
    return dates
