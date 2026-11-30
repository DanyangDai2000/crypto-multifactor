"""通用绩效指标：只做纯计算，不依赖本项目其它模块。"""

from __future__ import annotations

import numpy as np
import pandas as pd


def to_nav(net_ret: pd.Series) -> pd.Series:
    return (1.0 + net_ret.fillna(0.0)).cumprod()


def max_drawdown(nav: pd.Series) -> float:
    dd = nav / nav.cummax() - 1.0
    return float(dd.min())


def sharpe(net_ret: pd.Series, periods_per_year: int = 365) -> float:
    sd = net_ret.std()
    if not sd or np.isnan(sd):
        return float("nan")
    return float(net_ret.mean() / sd * np.sqrt(periods_per_year))


def ann_return(nav: pd.Series, periods_per_year: int = 365) -> float:
    years = len(nav) / periods_per_year
    if years <= 0:
        return float("nan")
    return float(nav.iloc[-1] ** (1.0 / years) - 1.0)
