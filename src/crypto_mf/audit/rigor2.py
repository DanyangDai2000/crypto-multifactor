"""补强第二轮：分层中性化 / DSR 口径修正 / 符号对齐泄漏检验。

输出：artifacts/rigor/
  neutralize_layers.csv   2 控 / 3 控 / 4 控 / 5 控 的残差 IC（区分是否含波动率）
  trials2.csv             DSR（日频口径修正）
  sign_leak.csv           扩展因子「全样本符号 vs 滚动符号」的一致率与无泄漏 IC
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from crypto_mf.data import loader as dl
from crypto_mf.factors import research as fr
from crypto_mf.paths import ARTIFACTS, ROOT

OUT = ARTIFACTS / "rigor"
OUT.mkdir(parents=True, exist_ok=True)

FOCUS = ["parkinson_30d", "vol_30d", "downside_vol_30d", "tail_count_30d",
         "amihud_60d", "age_days", "down_up_30d", "ret_1d"]


def _beta(close: pd.DataFrame) -> pd.DataFrame:
    ret1 = close.pct_change(fill_method=None)
    btc = ret1["BTCUSDT"]
    m_ret, m_btc = ret1.rolling(60).mean(), btc.rolling(60).mean()
    cov = ret1.sub(m_ret).mul(btc.sub(m_btc), axis=0).rolling(60).mean()
    return cov.div((btc.sub(m_btc) ** 2).rolling(60).mean(), axis=0)


def neutralize_layers(pool, fwd1, uni_map, dates, close):
    beta = _beta(close)
    base = {
        "log_qv": np.log1p(pool["quote_volume_30d"].clip(lower=0)),
        "age_days": pool["age_days"],
        "beta60": beta,
        "ret_30d": pool["ret_30d"],
        "vol_30d": pool["vol_30d"],
    }
    layers = {
        "ctrl2_size_age": ["log_qv", "age_days"],
        "ctrl3_size_beta_mom": ["log_qv", "beta60", "ret_30d"],
        "ctrl4_size_age_beta_mom": ["log_qv", "age_days", "beta60", "ret_30d"],
        "ctrl5_plus_vol": ["log_qv", "age_days", "beta60", "ret_30d", "vol_30d"],
    }
    rows = []
    for name in FOCUS:
        s = fr.xs_zscore(pool[name]) * -1.0
        ic_raw = float(fr.daily_ic(s, fwd1, uni_map, dates).mean())
        rec = {"factor": name, "ic_raw": ic_raw}
        for lname, cols in layers.items():
            r = fr.xs_neutralize(s, {c: base[c] for c in cols}, uni_map, dates)
            icn = fr.daily_ic(r, fwd1, uni_map, dates)
            rec[lname] = float(icn.mean())
            rec[lname + "_t"] = fr.newey_west_t(icn)
        rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "neutralize_layers.csv", index=False)
    print("  [A] 分层中性化")
    print(df[["factor", "ic_raw", "ctrl2_size_age", "ctrl4_size_age_beta_mom",
              "ctrl5_plus_vol"]].round(4).to_string(index=False))


def dsr_fixed():
    s = pd.read_csv(ARTIFACTS / "stage2_portfolio/final/summary.csv").iloc[0]
    nav = pd.read_csv(ARTIFACTS / "stage2_portfolio/final/nav.csv",
                      index_col=0, parse_dates=True)["net_ret"]
    trials = pd.read_csv(OUT / "trials.csv").iloc[0]
    n_trials = int(trials["n_total"])
    n = len(nav)
    sr_ann = float(s["sharpe"])
    sr = sr_ann / math.sqrt(365)          # 日频 Sharpe（DSR 要求单期口径）
    skew, kurt = float(nav.skew()), float(nav.kurt()) + 3.0  # pandas kurt 是超额峰度
    e = 0.5772156649
    sr0 = math.sqrt(1.0 / n) * (1 - e) * _ppf(1 - 1.0 / n_trials)
    den = math.sqrt(max(1e-9, 1 - skew * sr + (kurt - 1) / 4 * sr ** 2))
    dsr = _cdf((sr - sr0) * math.sqrt(n - 1) / den)
    # 单因子 t 检验下同样本长度所需的最小年化 Sharpe（Bonferroni）
    t_crit = _ppf(1 - 0.05 / (2 * n_trials))
    sr_min_ann = t_crit / math.sqrt(n) * math.sqrt(365)
    row = {"n_trials": n_trials, "n_days": n, "sharpe_ann": sr_ann, "sharpe_daily": sr,
           "sr0_daily_expected_max": sr0, "sr0_ann": sr0 * math.sqrt(365),
           "dsr": dsr, "skew": skew, "excess_kurt": kurt - 3,
           "sr_min_ann_bonferroni": sr_min_ann}
    pd.DataFrame([row]).to_csv(OUT / "trials2.csv", index=False)
    print(f"  [B] DSR（日频口径）：{dsr:.3f}；N={n_trials} 次试验下期望最大年化 Sharpe "
          f"{sr0*math.sqrt(365):.3f}，Bonferroni 门槛 {sr_min_ann:.3f}")


def sign_leak(pool, fwd1, uni_map, dates):
    """扩展因子：全样本符号对齐 vs 滚动 252 日符号对齐。"""
    rows = []
    for name in fr.EXT_ORDER:
        if name not in pool:
            continue
        z = fr.xs_zscore(pool[name])
        ic = fr.daily_ic(z, fwd1, uni_map, dates)
        full_sign = -1.0 if ic.mean() < 0 else 1.0
        ic_aligned = fr.daily_ic(z * full_sign, fwd1, uni_map, dates)

        roll = ic.rolling(252, min_periods=120).mean().shift(1)
        roll_sign = np.sign(roll).replace(0.0, np.nan)
        agree = float((np.sign(roll) == full_sign).mean())
        # 逐日按滚动符号对齐：先按日重算 IC 不可行，改为按段近似——
        # 用 rolling sign 的符号翻转点分段，段内符号一致
        sec = roll_sign.ffill()
        zs = z.mul(sec, axis=0)  # sign 已含方向：+1 直接用，-1 取负
        ic_roll = fr.daily_ic(zs, fwd1, uni_map, dates)
        rows.append({"factor": name, "ic_full_sign": float(ic_aligned.mean()),
                     "ic_rolling_sign": float(ic_roll.mean()),
                     "sign_agree": agree, "full_sign": full_sign})
    df = pd.DataFrame(rows).sort_values("sign_agree")
    df.to_csv(OUT / "sign_leak.csv", index=False)
    core = df[df["factor"].isin(["tail_count_30d", "resid_ret_1d", "vol_change_7_30", "down_up_30d"])]
    print("  [C] 符号对齐泄漏检验（核心因子）")
    print(core.round(4).to_string(index=False))
    print(f"      全样本符号与滚动符号平均一致率 {df['sign_agree'].mean():.3f}；"
          f"最小 {df['sign_agree'].min():.3f}")


def _cdf(x):
    return 0.5 * math.erfc(-x / math.sqrt(2))


def _ppf(p):
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    pl, ph = 0.02425, 1 - 0.02425
    if p < pl:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > ph:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


def main():
    uni_map = dl.universe_by_month()
    dates = dl.trading_dates()
    pool, close = fr.build_pool()
    fwd1 = fr.forward_returns(close, horizons=(1,))[1]
    neutralize_layers(pool, fwd1, uni_map, dates, close)
    dsr_fixed()
    sign_leak(pool, fwd1, uni_map, dates)


if __name__ == "__main__":
    main()
