"""路径唯一出处（config/paths.yaml 可覆盖顶层三个目录）。

所有模块只从这里取路径，不再出现 ``BASE / "data" / ...`` 这类拼接。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"

_DEFAULTS: Dict[str, str] = {"data": "data", "artifacts": "artifacts", "logs": "logs"}


def _load() -> Dict[str, str]:
    cfg = dict(_DEFAULTS)
    p = CONFIG_DIR / "paths.yaml"
    if not p.exists():
        return cfg
    try:
        import yaml
    except ImportError:
        return cfg
    with open(p, "r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}
    for k in cfg:
        if isinstance(loaded.get(k), str):
            cfg[k] = loaded[k]
    return cfg


_P = _load()

DATA: Path = ROOT / _P["data"]
ARTIFACTS: Path = ROOT / _P["artifacts"]
LOGS: Path = ROOT / _P["logs"]

# ---- data/：只放可作为输入的东西 ----
RAW: Path = DATA / "raw"                 # 原始 K 线 / funding（可重下）
INTERIM: Path = DATA / "interim"         # 中间产物（funding_raw）
PROCESSED: Path = DATA / "processed"     # 清洗后日频面板
DATA_META: Path = DATA / "metadata"      # 币种元数据 / 数据字典

# ---- artifacts/：可删除、可重跑的实验输出 ----
STAGE0: Path = ARTIFACTS / "stage0_data"
STAGE1: Path = ARTIFACTS / "stage1_factor"
STAGE2: Path = ARTIFACTS / "stage2_portfolio"
BETA: Path = ARTIFACTS / "beta_management"
STAGE3: Path = ARTIFACTS / "stage3_risk"
STAGE4: Path = ARTIFACTS / "stage4_robustness"

DIRS = {
    "data": DATA, "raw": RAW, "interim": INTERIM, "processed": PROCESSED,
    "metadata": DATA_META, "artifacts": ARTIFACTS, "logs": LOGS,
    "stage0": STAGE0, "stage1": STAGE1, "stage2": STAGE2,
    "beta": BETA, "stage3": STAGE3, "stage4": STAGE4,
}


def art(stage: str, *parts: str) -> Path:
    """artifacts 下的文件路径，自动建父目录。

    >>> art("stage2_portfolio", "final", "nav.csv")
    """
    p = STAGE2 if stage == "stage2_portfolio" else DIRS.get(stage, ARTIFACTS / stage)
    p = p.joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def ensure(*dirs: Path) -> None:
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)


def as_dict() -> Dict[str, Any]:
    return {k: str(v) for k, v in DIRS.items()}
