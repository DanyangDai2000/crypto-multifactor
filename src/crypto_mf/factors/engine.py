"""1-B 因子构造（无前视）：基础因子 + 完整因子池。

基础因子（阶段1 回测用，FACTOR_NAMES，按阶段2 因子研究结论定型）：
- ret_7d / ret_30d（动量/反转）
- parkinson_30d（低波，越小越好；用 high/low 振幅，比收盘价波动率信息更充分）
- amihud_60d（真流动性，越小越好；|ret|/成交额 的 60 日均值）

完整因子池（阶段2 因子研究用，对齐 README「因子池」）：
- 动量/反转：ret_1d / ret_3d / ret_7d / ret_14d / ret_30d
- 波动率：vol_14d / vol_30d / downside_vol_30d / parkinson_30d / parkinson_60d
- 流动性：volume_7d / volume_30d / quote_volume_7d / quote_volume_30d / amihud_30d / amihud_60d
- Funding：funding_sum_1d / _3d / _7d / funding_change / funding_z_30d

全部只用 t 日及之前的数据，无前视。
"""

import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd


from crypto_mf.data import loader as dl

FACTOR_NAMES = ["ret_7d", "ret_30d", "parkinson_30d", "amihud_60d"]


def _compute_all_factors() -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """算完整因子池，返回 ({因子名: date×symbol 宽表}, close 宽表)。"""
    kl = dl.load_klines()
    fund = dl.load_funding_daily()

    close = kl.pivot(index="date", columns="symbol", values="close").sort_index()
    high = kl.pivot(index="date", columns="symbol", values="high").sort_index()
    low = kl.pivot(index="date", columns="symbol", values="low").sort_index()
    volume = kl.pivot(index="date", columns="symbol", values="volume").sort_index()
    qv = kl.pivot(index="date", columns="symbol", values="quote_volume").sort_index()
    funding = fund.pivot(index="date", columns="symbol", values="funding_sum_1d").sort_index()
    funding_z = fund.pivot(index="date", columns="symbol", values="funding_z_30d").sort_index()

    ret_1d = close.pct_change(fill_method=None)

    # 动量 / 反转
    ret_3d = close / close.shift(3) - 1
    ret_7d = close / close.shift(7) - 1
    ret_14d = close / close.shift(14) - 1
    ret_30d = close / close.shift(30) - 1

    # 波动率
    vol_14d = ret_1d.rolling(14).std(ddof=1)
    vol_30d = ret_1d.rolling(30).std(ddof=1)
    neg_ret = ret_1d.where(ret_1d < 0, 0.0)
    downside_30d = (neg_ret ** 2).rolling(30).mean() ** 0.5  # 下行波动（半方差开根）
    ln_hl = np.log(high / low)
    parkinson_30d = (ln_hl ** 2).rolling(30).mean().div(4 * np.log(2)).pow(0.5)
    parkinson_60d = (ln_hl ** 2).rolling(60).mean().div(4 * np.log(2)).pow(0.5)

    # 流动性
    volume_7d = volume.rolling(7).mean()
    volume_30d = volume.rolling(30).mean()
    qv_7d = qv.rolling(7).mean()
    qv_30d = qv.rolling(30).mean()
    amihud_30d = (ret_1d.abs() / qv).replace([np.inf, -np.inf], np.nan).rolling(30).mean()
    amihud_60d = (ret_1d.abs() / qv).replace([np.inf, -np.inf], np.nan).rolling(60).mean()

    # Funding
    funding_3d = funding.rolling(3).sum()
    funding_7d = funding.rolling(7).sum()
    funding_change = funding.diff()

    factors = {
        "ret_1d": ret_1d,
        "ret_3d": ret_3d,
        "ret_7d": ret_7d,
        "ret_14d": ret_14d,
        "ret_30d": ret_30d,
        "vol_14d": vol_14d,
        "vol_30d": vol_30d,
        "downside_vol_30d": downside_30d,
        "parkinson_30d": parkinson_30d,
        "parkinson_60d": parkinson_60d,
        "volume_7d": volume_7d,
        "volume_30d": volume_30d,
        "quote_volume_7d": qv_7d,
        "quote_volume_30d": qv_30d,
        "amihud_30d": amihud_30d,
        "amihud_60d": amihud_60d,
        "funding_sum_1d": funding,
        "funding_sum_3d": funding_3d,
        "funding_sum_7d": funding_7d,
        "funding_change": funding_change,
        "funding_z_30d": funding_z,
    }
    return factors, close


def build_factor_panel() -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """阶段1：只返回基础因子（对齐阶段2 研究结论定型后的口径）。"""
    factors, close = _compute_all_factors()
    basic = {k: factors[k] for k in FACTOR_NAMES}
    return basic, close


def build_factor_library() -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """阶段2：返回完整因子池。"""
    return _compute_all_factors()


def build_quote_volume_30d() -> pd.DataFrame:
    """Baseline 2（流动性 TopK 等权）用的度量：quote_volume 的 30 日均值（date×symbol 宽表）。"""
    kl = dl.load_klines()
    qv = kl.pivot(index="date", columns="symbol", values="quote_volume").sort_index()
    return qv.rolling(30).mean()
