import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

"""定型参数只有一处出处：yaml 与代码默认值一致，且代码里没有硬编码。"""

from crypto_mf import config as cfg  # noqa: E402
from crypto_mf.verify import config_consistency as cc  # noqa: E402


def test_yaml_matches_defaults():
    ok, problems = cc.check_yaml_vs_defaults()
    assert ok, "strategy.yaml 与 _DEFAULTS 不一致：" + "; ".join(problems)


def test_no_hardcoded_params():
    ok, hits = cc.check_hardcoded()
    assert ok, "发现硬编码定型参数：\n" + "\n".join(hits)


def test_digest_shape():
    d = cfg.digest()
    assert len(d) == 12 and all(c in "0123456789abcdef" for c in d)


if __name__ == "__main__":
    test_yaml_matches_defaults()
    test_no_hardcoded_params()
    test_digest_shape()
    print("PASS test_config_consistency")
