import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

"""尽调审计链必须可被 run_stage 调度：模块可 import、都有 main()、无 sys.path hack。"""

MODULES = ["sign_audit", "inference", "walkforward", "rigor", "ledger", "freedom",
           "overfit", "rigor2", "tables", "figures"]

# tables 的 neutralize / bootstrap 两张表读 rigor / rigor2 的产物，顺序不能颠倒；
# ledger 与 freedom 读 rigor.walkforward 落盘的网格与收益矩阵，必须在 rigor 之后；
# freedom 的结构敏感性读 ledger 的合计，必须在 ledger 之后；
# rigor2 的 DSR 读 rigor.trials 写出的 N_trials，必须在 ledger 之后。
CHAIN = ["sign_audit", "inference", "walkforward", "rigor", "ledger", "freedom",
         "overfit", "rigor2", "tables", "figures"]


def test_modules_importable():
    for name in MODULES:
        m = importlib.import_module(f"crypto_mf.audit.{name}")
        assert callable(getattr(m, "main", None)), f"{name} 缺少 main()"


def test_registered_in_run_stage():
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_stage

    assert "audit" in run_stage.STAGES, "run_stage.STAGES 里没有 audit"
    assert callable(run_stage.STAGES["audit"][2])


def test_no_path_hack():
    for name in MODULES:
        src = (ROOT / "src" / "crypto_mf" / "audit" / f"{name}.py").read_text(encoding="utf-8")
        assert "sys.path.insert" not in src, f"{name} 仍有 sys.path hack"


def test_figures_dependency_declared():
    req = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert "matplotlib" in req, "requirements.txt 未声明 matplotlib"


def test_chain_order():
    """audit 链里 tables 必须排在 rigor2 之后（它读 neutralize_layers.csv）。"""
    src = (ROOT / "scripts" / "run_stage.py").read_text(encoding="utf-8")
    body = src.split("def audit()")[1].split("_call(m.main)")[0]
    seq = body.split("for m in (")[1].split(")")[0]
    order = [t.strip() for t in seq.split(",") if t.strip()]
    assert order == CHAIN, f"audit 顺序变了：{order}"


if __name__ == "__main__":
    test_modules_importable()
    test_registered_in_run_stage()
    test_no_path_hack()
    test_figures_dependency_declared()
    test_chain_order()
    print("PASS test_audit_wiring")
