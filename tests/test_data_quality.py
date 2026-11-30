import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

"""输入数据完整、字段齐全，且 universe 不含未来信息。"""

import pandas as pd  # noqa: E402

from crypto_mf.paths import PROCESSED, STAGE0  # noqa: E402

KLINES = PROCESSED / "klines_daily.csv"
FUNDING = PROCESSED / "funding_daily.csv"
UNIVERSE = STAGE0 / "universe" / "monthly_universe.csv"


def test_files_exist():
    for p in (KLINES, FUNDING, UNIVERSE):
        assert p.exists(), f"缺文件 {p}"
        assert p.stat().st_size > 1e5, f"文件过小 {p}"


def test_klines_columns():
    cols = set(pd.read_csv(KLINES, nrows=5).columns)
    assert {"ts", "symbol", "open", "high", "low", "close", "volume", "quote_volume"} <= cols


def test_funding_columns():
    cols = set(pd.read_csv(FUNDING, nrows=5).columns)
    assert {"ts", "symbol", "funding_sum_1d", "funding_z_30d"} <= cols


def test_universe_no_lookahead():
    uni = pd.read_csv(UNIVERSE)
    assert {"month", "asof_date", "symbol", "universe_flag"} <= set(uni.columns)
    asof = pd.to_datetime(uni["asof_date"])
    month_start = pd.to_datetime(uni["month"] + "-01")
    assert (asof < month_start).all(), "存在 asof_date 晚于生效月的记录（前视）"


def test_universe_width():
    uni = pd.read_csv(UNIVERSE)
    pool = uni[uni["universe_flag"] == 1]
    size = pool.groupby("month")["symbol"].nunique()
    assert size.max() <= 30, f"生效池宽度超 30：{size.max()}"
    assert size.min() >= 5, f"生效池过窄：{size.min()}"


if __name__ == "__main__":
    for fn in (test_files_exist, test_klines_columns, test_funding_columns,
               test_universe_no_lookahead, test_universe_width):
        fn()
        print("  ok", fn.__name__)
    print("PASS test_data_quality")
