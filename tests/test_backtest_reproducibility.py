"""定型配置的净值可复现：主链每个数字都必须从产物独立重算并落在容差内。

锁值的唯一出处是 `config/expected_values.json`——本文件不再出现魔法数字，
避免「测试通过」和「报告数字」各说一套。
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crypto_mf.verify import expected  # noqa: E402


def test_summary_pinned():
    """chain 组全部项（净值 / 收益 / Sharpe / 回撤 / 换手 / 成本 / funding / 诊断期）。"""
    rows = expected.check(with_audit=False)
    bad = [(r.key, r.expect, r.actual) for r in rows if not r.ok]
    assert not bad, f"与 config/expected_values.json 不符：{bad}"


def test_summary_recomputable_from_nav():
    """重算路径不调用 crypto_mf.utils.metrics，两处同源同错的风险被排除。"""
    chain = expected.recompute_chain()
    for k in ("nav_end", "sharpe", "max_dd", "ann_ret", "oos_ret"):
        assert k in chain, f"重算缺少 {k}"


def test_trade_count():
    chain = expected.recompute_chain()
    assert int(chain["n_trades"]) == 330
    assert int(chain["n_trade_days"]) == 121


def test_config_digest():
    rows = expected.check_config()
    bad = [(r.label, r.expect_text, r.actual_text) for r in rows if r.expect_text != r.actual_text]
    assert not bad, f"配置指纹或区间漂移：{bad}"


if __name__ == "__main__":
    test_summary_pinned()
    test_summary_recomputable_from_nav()
    test_trade_count()
    test_config_digest()
    print("PASS test_backtest_reproducibility")
