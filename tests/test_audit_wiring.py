import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

"""尽调审计链必须可被 run_stage 调度：模块可 import、都有 main()、无 sys.path hack。"""

MODULES = ["sign_audit", "inference", "walkforward", "rigor", "rigor2", "figures"]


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


if __name__ == "__main__":
    test_modules_importable()
    test_registered_in_run_stage()
    test_no_path_hack()
    test_figures_dependency_declared()
    print("PASS test_audit_wiring")
