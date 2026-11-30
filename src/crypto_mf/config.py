"""定型配置加载器（阶段5 收口）。

单一出处原则：
    所有定型参数（回测区间 / 成本 / 因子权重 / 组合约束）只能来自
    ``config/strategy.yaml``。脚本里不允许再出现 ``MAX_K = 10`` 这类硬编码。

两层接口：
    1. 扁平常量（最常用）：``from config import MAX_K, FUNDING_LAMBDA``
    2. 点路径取值：``CFG.get("portfolio.max_k", 10)``

兜底策略：
    yaml 缺失、字段缺失、依赖未装时，全部回落到本文件内的 ``_DEFAULTS``。
    回落到默认值不会改变结果（默认值与 yaml 内容一致），但会在 ``warnings``
    里留痕，避免「以为读了 yaml 实际读的是代码默认值」这种静默错误。

用法：
    from crypto_mf import config as cfg
    print(cfg.summary())        # 打印配置指纹，各阶段输出第一行建议打这个
    k = cfg.MAX_K
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional

from crypto_mf.paths import CONFIG_DIR

STRATEGY_PATH = CONFIG_DIR / "strategy.yaml"

# yaml 缺失或字段缺失时的兜底值。必须与 config/strategy.yaml 保持一致。
_DEFAULTS: Dict[str, Any] = {
    "meta.label": "lambda=1 / 3D / buffer=2.0 / no-cap",
    "backtest.start": "2020-09-01",
    "backtest.oos_start": "2025-01-01",
    "backtest.init_capital": 100000.0,
    "cost.taker_fee": 0.0004,
    "cost.slippage": 0.0005,
    "alpha.factor_weights": {
        "parkinson_30d": 1.0,
        "vol_30d": 1.0,
        "tail_count_30d": 0.5,
    },
    "alpha.winsor_k": 3.0,
    "alpha.tail_window": 30,
    "alpha.tail_abs_ret_threshold": 0.20,
    "portfolio.max_k": 10,
    "portfolio.min_k": 5,
    "portfolio.denom": 3,
    "portfolio.buffer": 2.0,
    "portfolio.rebalance_freq": 3,
    "portfolio.funding_lambda": 1.0,
    "portfolio.weight_cap": None,
}

warnings: list = []


def _flatten(node: Any, prefix: str = "") -> Dict[str, Any]:
    """把嵌套 dict 压成 "a.b.c" → value 的扁平表（只拆 dict，不拆 list）。

    dict 节点同时保留父键与展开后的子键：
    ``alpha.factor_weights`` → {"parkinson_30d": 1.0, ...}
    ``alpha.factor_weights.vol_30d`` → 1.0
    这样既能整块取因子权重表，也能按点路径取单个权重。
    """
    if not isinstance(node, dict):
        return {prefix: node} if prefix else {}
    out: Dict[str, Any] = {}
    for k, v in node.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out[key] = v
            out.update(_flatten(v, key))
        else:
            out[key] = v
    return out


def _load() -> Dict[str, Any]:
    flat = dict(_DEFAULTS)
    if not STRATEGY_PATH.exists():
        warnings.append(f"未找到 {STRATEGY_PATH}，全部使用代码内默认值")
        return flat
    try:
        import yaml  # 延迟导入：缺 pyyaml 时仍可用默认值跑通
    except ImportError:
        warnings.append("未安装 pyyaml，全部使用代码内默认值（pip install pyyaml）")
        return flat

    with open(STRATEGY_PATH, "r", encoding="utf-8") as f:
        loaded = _flatten(yaml.safe_load(f) or {})
    flat.update(loaded)

    missing = [k for k in _DEFAULTS if k not in loaded]
    if missing:
        warnings.append(f"strategy.yaml 缺少 {len(missing)} 个字段，已用默认值补齐：{missing}")
    return flat


_VALUES = _load()


def get(key: str, default: Optional[Any] = None) -> Any:
    """点路径取值：get("portfolio.max_k")。"""
    return _VALUES.get(key, default)


# ------------------------------------------------------------------ 扁平常量
LABEL: str = get("meta.label")
START: str = get("backtest.start")
OOS_START: str = get("backtest.oos_start")
INIT_CAPITAL: float = float(get("backtest.init_capital"))

TAKER_FEE: float = float(get("cost.taker_fee"))
SLIPPAGE: float = float(get("cost.slippage"))
COST_RATE: float = TAKER_FEE + SLIPPAGE          # 单边合计 0.09%

FACTOR_WEIGHTS: Dict[str, float] = dict(get("alpha.factor_weights"))
WINSOR_K: float = float(get("alpha.winsor_k"))
TAIL_WINDOW: int = int(get("alpha.tail_window"))
TAIL_ABS_RET: float = float(get("alpha.tail_abs_ret_threshold"))
TAIL_WEIGHT: float = float(FACTOR_WEIGHTS.get("tail_count_30d", 0.5))

MAX_K: int = int(get("portfolio.max_k"))
MIN_K: int = int(get("portfolio.min_k"))
DENOM: int = int(get("portfolio.denom"))
BUFFER: float = float(get("portfolio.buffer"))
FREQ: int = int(get("portfolio.rebalance_freq"))
FUNDING_LAMBDA: float = float(get("portfolio.funding_lambda"))
WEIGHT_CAP: Optional[float] = get("portfolio.weight_cap")


def as_dict() -> Dict[str, Any]:
    """完整扁平配置（写进结果文件或日志）。"""
    return dict(_VALUES)


def digest() -> str:
    """配置指纹：用于标记「这批结果由哪份配置产生」。"""
    payload = json.dumps(_VALUES, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def summary() -> str:
    """一行配置指纹 + 多行关键参数，适合打印在每个阶段输出的开头。"""
    lines = [
        f"[config] {LABEL}  digest={digest()}",
        f"         区间 {START} ~ end（封存期 {OOS_START} 起）"
        f" | 成本 单边 {COST_RATE:.2%}（taker {TAKER_FEE:.2%} + 滑点 {SLIPPAGE:.2%}）",
        f"         因子 {FACTOR_WEIGHTS} | K=min({MAX_K}, M/{DENOM})，K<{MIN_K} 空仓"
        f" | buffer={BUFFER} | 调仓 {FREQ}D | λ={FUNDING_LAMBDA}"
        f" | cap={WEIGHT_CAP if WEIGHT_CAP else '无'}",
    ]
    for w in warnings:
        lines.append(f"         ⚠ {w}")
    return "\n".join(lines)
