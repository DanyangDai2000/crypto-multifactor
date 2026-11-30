import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

"""定型配置的净值可复现：从 net_ret 重算指标，必须与汇总表逐位一致。"""

import pandas as pd  # noqa: E402

from crypto_mf.paths import STAGE2  # noqa: E402
from crypto_mf.utils import metrics  # noqa: E402

SUMMARY = STAGE2 / "final" / "summary.csv"
NAV = STAGE2 / "final" / "nav.csv"

# 报告 4.4 定型配置（λ=1 / 3D / buffer=2.0 / no-cap），full 收益口径
# （open→close 日内 + 隔夜 gap，与 BTC close→close 基准同口径）
EXPECT = {"nav_end": 2.900129, "sharpe": 0.608822, "max_dd": -0.819678}
TOL = 1e-5


def test_summary_pinned():
    s = pd.read_csv(SUMMARY).iloc[0]
    for k, v in EXPECT.items():
        assert abs(float(s[k]) - v) < TOL, f"{k}: {s[k]} != {v}"


def test_summary_recomputable_from_nav():
    s = pd.read_csv(SUMMARY).iloc[0]
    nav_df = pd.read_csv(NAV, index_col=0, parse_dates=True)
    nav = nav_df["nav"]
    net = nav_df["net_ret"]

    assert abs(nav.iloc[-1] - float(s["nav_end"])) < 1e-9
    assert abs(metrics.sharpe(net) - float(s["sharpe"])) < 1e-6
    assert abs(metrics.max_drawdown(nav) - float(s["max_dd"])) < 1e-9


def test_trade_count():
    s = pd.read_csv(SUMMARY).iloc[0]
    assert int(s["n_trades"]) == 330
    assert int(s["n_trade_days"]) == 121


if __name__ == "__main__":
    test_summary_pinned()
    test_summary_recomputable_from_nav()
    test_trade_count()
    print("PASS test_backtest_reproducibility")
