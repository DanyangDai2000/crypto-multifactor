"""试验账本：把「617 次试验」拆成可逐项核对的条目，并披露 DSR 的全部输入。

回应评审两点：
  1) 「617 不是可验证的完整研究路径账本」→ 每一条都给出产物文件与行数（或代码常量），
     合计由文件行数自动求和，不再手写总数。
  2) 「DSR 输入披露不充分」→ 输出 dsr_inputs.csv，把 N / T / SR / 偏度 / 峰度 /
     年化因子 / 期望最大 SR / Bonferroni 门槛 / 统计量分子分母逐项列出。

输出：artifacts/rigor/
  trials_ledger.csv   逐项账本（group / item / count / basis / source / note）
  dsr_inputs.csv      DSR 全输入

运行：.venv/bin/python scripts/run_stage.py audit（在 rigor2 之后）
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from crypto_mf.paths import ARTIFACTS

RIGOR = ARTIFACTS / "rigor"
SENS = ARTIFACTS / "stage2_portfolio" / "sensitivity"
TRADABLE = ARTIFACTS / "tradable"
BETA = ARTIFACTS / "beta_management"
RISK = ARTIFACTS / "stage3_risk"

# 37 个因子上实际跑过的检测项（代码里逐项实现，此处枚举以让「13」可核对）
FACTOR_CHECKS = [
    "ic_mean",            # 日度 rank IC 均值
    "icir",               # IC / IC 标准差
    "nw_t",               # Newey-West t（lag 5）
    "ic_by_year",         # 分年 IC
    "quantile_q5_q1",     # 五分组单调性与 Q5−Q1
    "ic_decay",           # 1/3/7/14 日衰减
    "rolling_252d",       # 滚动 252 日 IC 稳定性
    "bootstrap_ci",       # block bootstrap 95% 区间
    "fdr_bh",             # Benjamini-Hochberg
    "neutralize_5ctrl",   # 五控中性化
    "sign_leak",          # 全样本符号 vs 滚动符号
    "ic_by_regime",       # 牛熊震荡分区间 IC
    "ic_oos",             # 后段诊断期 IC
]


def _rows(path: pd.DataFrame, drop: int = 0) -> int:
    return max(0, len(path) - drop)


def _count_csv(p, drop: int = 0) -> int:
    try:
        return _rows(pd.read_csv(p), drop)
    except Exception:
        return 0


def build_ledger() -> pd.DataFrame:
    rows = []

    def add(group, item, count, basis, source, note=""):
        rows.append({"group": group, "item": item, "count": int(count),
                     "basis": basis, "source": source, "note": note})

    n_pool = 37
    add("因子单因子检验", f"{n_pool} 因子 × {len(FACTOR_CHECKS)} 项检测",
        n_pool * len(FACTOR_CHECKS), "enumerated",
        "src/crypto_mf/factors/research.py + audit/{rigor,rigor2,tables}.py",
        "13 项检测清单见 ledger.FACTOR_CHECKS，逐项在代码中实现")

    if (RIGOR / "walkforward_grid.csv").exists():
        add("参数网格", "λ × freq × buffer 全组合（4×3×4）",
            _count_csv(RIGOR / "walkforward_grid.csv"), "file_rows",
            "artifacts/rigor/walkforward_grid.csv", "RC/SPA/PBO 的候选矩阵即此 48 组")

    if (SENS / "grid.csv").exists():
        add("敏感性扫描", "单维扰动 / 池依赖 / 起点扰动 / 持仓宽度",
            _count_csv(SENS / "grid.csv", drop=1), "file_rows",
            "artifacts/stage2_portfolio/sensitivity/grid.csv", "扣除「基准」1 行")

    if (TRADABLE / "variants.csv").exists():
        add("实盘化模块", "现金仓位 / DD 阶梯 / 波动预算 / 硬过滤 / funding 约束",
            _count_csv(TRADABLE / "variants.csv"), "file_rows",
            "artifacts/tradable/variants.csv", "")

    beta_files = ["s1_k_grid.csv", "s2_hedge_grid.csv", "s3_no_leverage.csv",
                  "s4_regime.csv", "s6_weighting.csv", "s7_width_rule.csv",
                  "s8_candidate.csv"]
    n_beta = sum(_count_csv(BETA / f) for f in beta_files)
    if n_beta:
        add("beta 管理", "分宽度 / 对冲网格 / 无杠杆 / 分状态 / 加权 / 宽度规则 / 候选",
            n_beta, "file_rows",
            "artifacts/beta_management/s{1,2,3,4,6,7,8}_*.csv",
            "s5 分年表与 s9 归因表不计入（非独立试验）")

    if (RISK / "summary.csv").exists():
        add("风控方案", "波动目标 / 趋势 / 回撤停机 / 叠加",
            _count_csv(RISK / "summary.csv", drop=1), "file_rows",
            "artifacts/stage3_risk/summary.csv", "扣除「无风控（满仓）」1 行")

    df = pd.DataFrame(rows)
    total = int(df["count"].sum())
    df.loc[len(df)] = {"group": "合计", "item": "用于 DSR 的 N_trials",
                       "count": total, "basis": "sum",
                       "source": "本表各行求和",
                       "note": "旧口径 617 为事后粗估；未计入两种 WF 的段级选参"
                               "（48 组与 96 组候选各滚 9 段、每段选 1 次，共 18 次；两候选集并集 108 组、"
                               "段内评估 9×48+9×96=1,296 次，均复用同一批候选收益矩阵）"
                               "与 PBO 的 924 个组合（非独立试验）"}
    return df


def dsr_inputs(n_trials: int) -> pd.DataFrame:
    """DSR（Bailey & López de Prado 2014）全部输入与中间量。"""
    s = pd.read_csv(ARTIFACTS / "stage2_portfolio/final/summary.csv").iloc[0]
    nav = pd.read_csv(ARTIFACTS / "stage2_portfolio/final/nav.csv",
                      index_col=0, parse_dates=True)["net_ret"].astype(float)
    T = len(nav)
    sr_ann = float(s["sharpe"])
    sr = sr_ann / math.sqrt(365)
    skew = float(nav.skew())
    exk = float(nav.kurt())          # pandas kurt 即超额峰度
    kurt = exk + 3.0

    e = 0.5772156649
    from math import erf, sqrt

    def ppf(p):
        # Acklam 近似（与 rigor.py 同实现）
        a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
             1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
        b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
             6.680131188771972e+01, -1.328068155288572e+01]
        c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
             -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
        d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
             3.754408661907416e+00]
        plow, phigh = 0.02425, 1 - 0.02425
        if p < plow:
            q = math.sqrt(-2 * math.log(p))
            return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
                   ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
        if p > phigh:
            q = math.sqrt(-2 * math.log(1 - p))
            return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
                    ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
               (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)

    z = (1 - e) * ppf(1 - 1.0 / n_trials)
    sr0 = math.sqrt(1.0 / T) * z
    num = (sr - sr0) * math.sqrt(T - 1)
    den = math.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr ** 2))
    dsr = 0.5 * math.erfc(-(num / den) / math.sqrt(2))
    t_crit = ppf(1 - 0.05 / (2 * n_trials))
    sr_min = t_crit / math.sqrt(T) * math.sqrt(365)

    rows = [
        ("N", "试验次数（来自 trials_ledger 合计）", n_trials, "count"),
        ("T", "日收益样本长度", T, "days"),
        ("ann_factor", "年化因子 sqrt(365)，crypto 全年交易", 365, "x"),
        ("SR_ann", "观测年化 Sharpe（定型配置）", sr_ann, "x"),
        ("SR_period", "观测单期 Sharpe = SR_ann / sqrt(365)", sr, "x"),
        ("skew", "日收益偏度", skew, "x"),
        ("excess_kurt", "日收益超额峰度", exk, "x"),
        ("E[max SR] daily", "N 次试验下期望最大单期 Sharpe", sr0, "x"),
        ("E[max SR] ann", "同上，年化", sr0 * math.sqrt(365), "x"),
        ("DSR num", "(SR − E[max]) × sqrt(T−1)", num, "x"),
        ("DSR den", "sqrt(1 − γ3·SR + (γ4−1)/4·SR²)", den, "x"),
        ("DSR", "Φ(num / den)", dsr, "prob"),
        ("Bonferroni t_crit", "α=0.05 双侧、N 次试验", t_crit, "x"),
        ("Bonferroni SR_ann", "该门槛对应的最小年化 Sharpe", sr_min, "x"),
    ]
    return pd.DataFrame(rows, columns=["input", "definition", "value", "unit"])


def main() -> None:
    print("=" * 100)
    print("试验账本 + DSR 输入披露")
    print("=" * 100)
    led = build_ledger()
    led.to_csv(RIGOR / "trials_ledger.csv", index=False, encoding="utf-8-sig")
    total = int(led.loc[led["group"] == "合计", "count"].iloc[0])
    print(f"[1/2] 账本 {len(led) - 1} 项，合计 N_trials = {total}")
    for _, r in led.iloc[:-1].iterrows():
        print(f"      {r['group']:<12s} {r['count']:>4d}  [{r['basis']}]")
    print(f"      旧口径 617（事后粗估）→ 现口径 {total}（逐项可核对）")

    dsr = dsr_inputs(total)
    dsr.to_csv(RIGOR / "dsr_inputs.csv", index=False, encoding="utf-8-sig")
    v = dict(zip(dsr["input"], dsr["value"]))
    print(f"[2/2] DSR 输入：N={int(v['N'])}, T={int(v['T'])}, SR_ann={v['SR_ann']:.4f}, "
          f"skew={v['skew']:.3f}, exk={v['excess_kurt']:.3f}")
    print(f"      E[max SR] ann={v['E[max SR] ann']:.4f}, Bonferroni 门槛={v['Bonferroni SR_ann']:.4f}, "
          f"DSR={v['DSR']:.4f}")
    print(f"[归档] {RIGOR}")


if __name__ == "__main__":
    main()
