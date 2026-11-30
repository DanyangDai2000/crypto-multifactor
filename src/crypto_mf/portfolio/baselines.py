"""基准组合的目标权重构造（与策略同一时序口径）。

- Baseline 1：Universe 等权 —— 当月 universe 池内、t 日有行情的 symbol 等权持有。
- Baseline 2：流动性 TopK 等权 —— 池内按 quote_volume_30d 排序取 TopK，等权；
  K_t 与策略一致（min(10, floor(M_t/3))，K_t<5 空仓）。

时序同策略：targets[t]（t 日收盘生成）→ t+1 日开盘成交（成交逻辑在 portfolio）。
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd


from crypto_mf import config as cfg


def _daily_active(pool, close, t):
    """池内、t 日有 close 数据的 symbol（保持传入 pool 的排序）。"""
    if t not in close.index:
        return []
    row = close.loc[t].reindex(pool)
    return [s for s in pool if pd.notna(row.get(s))]


def generate_universe_equal_targets(universe_map, dates, close) -> pd.DataFrame:
    """Baseline 1：Universe 等权（池内当日有行情的 symbol 等权 1/N）。"""
    all_symbols = sorted({s for pool in universe_map.values() for s in pool})
    targets = pd.DataFrame(0.0, index=pd.DatetimeIndex(list(dates)), columns=all_symbols)

    for t in dates:
        month = str(t.to_period("M"))
        pool = sorted(universe_map.get(month, ()))
        active = _daily_active(pool, close, t)
        if not active:
            continue
        w = 1.0 / len(active)
        targets.loc[t, active] = w

    return targets


def generate_liquidity_topk_targets(universe_map, dates, close, qv30d) -> pd.DataFrame:
    """Baseline 2：流动性 TopK 等权（quote_volume_30d 排序取 TopK，K_t 同策略）。"""
    all_symbols = sorted({s for pool in universe_map.values() for s in pool})
    targets = pd.DataFrame(0.0, index=pd.DatetimeIndex(list(dates)), columns=all_symbols)

    for t in dates:
        month = str(t.to_period("M"))
        pool = sorted(universe_map.get(month, ()))
        if not pool:
            continue
        if t not in qv30d.index:
            continue
        row = qv30d.loc[t].reindex(pool).astype(float).dropna()
        if row.empty:
            continue

        M_t = len(row)
        K_t = min(cfg.MAX_K, M_t // cfg.DENOM)
        if K_t < cfg.MIN_K:
            continue  # 池太窄，空仓（与策略一致）

        top = row.nlargest(K_t).index
        targets.loc[t, top] = 1.0 / K_t

    return targets
