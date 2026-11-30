import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

"""无前视闸门：复用 verify.lookahead 的 A/B 两类检查。"""

from crypto_mf.verify import lookahead  # noqa: E402


def test_no_lookahead():
    assert lookahead.main() == 0


if __name__ == "__main__":
    assert lookahead.main() == 0
    print("PASS test_no_lookahead")
