"""1-D 组合：等权持仓，信号收盘后生成、next open 成交。

口径：
- targets[t]（t 日收盘生成）→ t+1 日开盘成交。
- positions[t] = targets[t-1]（t 日开盘建仓，持有到 t 收盘）。
- 首日无前一日信号，持仓为 0。
"""

import pandas as pd


def build_positions(targets: pd.DataFrame) -> pd.DataFrame:
    """targets 前移一天得到实际持仓（date × symbol 权重矩阵）。"""
    positions = targets.shift(1).fillna(0.0)
    return positions
