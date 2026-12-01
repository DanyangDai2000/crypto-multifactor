"""设计自由度台账：把「没进 DSR 的结构选择」逐条列出来，并量化代价。

回应评审：「已做 walk-forward、DSR 与参数扰动；但多项设计仍基于全样本决定，
诊断期已被观察。」——DSR 只对「跑过的试验」计数（651 项），对「结构上选了哪种
池、哪套权重、哪条切线」完全不计价。本节把后者显式记账。

三张产物：
  design_freedom.csv   结构选择台账（每行：取值 / 何时决定 / 是否进 DSR / 敏感性证据）
  dsr_struct.csv       把结构自由度按 k 个二选一放大后，DSR 与 Bonferroni 门槛怎么变
  oos_cut.csv          诊断期切线前后移动 5 档，诊断期收益 / Sharpe / beta 占比怎么变

口径说明：
  * 「进 DSR」= 该维度是否出现在 trials_ledger 的 651 项里（即是否被当作一次试验）。
  * 结构自由度不可数，因此 dsr_struct.csv 给的是「若把 k 个结构选择各视为 2 选 1，
    等效 N 放大 2^k 倍」的条件敏感性，不是真实 N。
  * oos_cut.csv 只重算净值切片，不重跑回测（回测收益序列与切线无关）。

运行：.venv/bin/python scripts/run_stage.py audit（在 ledger 之后）
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from crypto_mf import config as cfg
from crypto_mf.paths import ARTIFACTS

RIGOR = ARTIFACTS / "rigor"
SENS = ARTIFACTS / "stage2_portfolio" / "sensitivity"
FINAL = ARTIFACTS / "stage2_portfolio" / "final"


def _ppf(p: float) -> float:
    """Acklam 正态分位近似（与 rigor.py / ledger.py 同实现，避免额外依赖）。"""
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


def _cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2))


def _dsr(n_trials: float, sr_ann: float, T: int, skew: float, exk: float):
    """Bailey & López de Prado (2014) DSR，全部用单期量纲。"""
    sr = sr_ann / math.sqrt(365)
    e = 0.5772156649
    z = (1 - e) * _ppf(1 - 1 / n_trials)
    sr0 = math.sqrt(1.0 / T) * z
    num = (sr - sr0) * math.sqrt(T - 1)
    den = math.sqrt(1 - skew * sr + ((exk + 3) - 1) / 4 * sr ** 2)
    return _cdf(num / den), sr0


# ---------------------------------------------------------------- 1. 结构选择台账
def _sens_row(dim: str):
    """从敏感性汇总取该维度的净值倍数与 Sharpe 跨度。"""
    p = SENS / "summary.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p, encoding="utf-8-sig")
    r = df[df["dim"] == dim]
    if r.empty:
        return None
    r = r.iloc[0]
    return float(r["nav_ratio"]), float(r["sharpe_span"]), int(r["n_levels"])


def _fmt(dim: str, label: str) -> str:
    s = _sens_row(dim)
    if s is None:
        return "未做单维扫描"
    ratio, span, n = s
    return f"{dim} {n} 档：净值 {ratio:.2f}x、Sharpe 跨度 {span:.3f}"


def build_freedom() -> pd.DataFrame:
    rows = [
        # ---- 池定义
        dict(category="可交易池", choice="排序字段", value="quote_volume_30d（30 日成交额）",
             decided_on="先验", in_dsr="否", evidence="未做单维扫描",
             note="流动性是「可执行」的必要条件，不是从收益反推的"),
        dict(category="可交易池", choice="池宽", value="月度 Top30",
             decided_on="先验", in_dsr="否", evidence=_fmt("池依赖", "池宽"),
             note="TopN 换掉后净值 1.32~2.99，是本项目最大的单项结构依赖"),
        dict(category="可交易池", choice="上市满", value="180 日",
             decided_on="先验", in_dsr="否", evidence="未做单维扫描",
             note="防「上市初期价格失真」，也顺带堵未来上市币"),
        dict(category="可交易池", choice="重排频率", value="月末重排、月内固定",
             decided_on="先验", in_dsr="否", evidence="未做单维扫描",
             note="周内重排会引入月内流动性突变，未测"),
        # ---- 因子集
        dict(category="因子集", choice="因子池规模", value="37（21 基础 + 16 扩展）",
             decided_on="全样本", in_dsr="否",
             evidence="嵌套 WF 中因子集参与滚动选择，distinct_picks=3",
             note="37 → 4 的收缩用了全样本 IC 与中性化结果"),
        dict(category="因子集", choice="入组合因子", value="parkinson / vol / tail + amihud 过滤",
             decided_on="全样本", in_dsr="否", evidence="只做了逐层剔除，未做「去掉某核心因子重跑」",
             note="第3章评级基于全样本 FDR 与四控 IC"),
        # ---- 权重
        dict(category="因子权重", choice="复合权重", value="1 / 1 / 0.5（tail 半权）",
             decided_on="全样本", in_dsr="否", evidence="未做权重网格",
             note="权重只影响排序边际，但「半权」这个数没有优化也没有敏感性"),
        dict(category="组合形式", choice="加权方式", value="等权",
             decided_on="先验", in_dsr="否", evidence=_fmt("权重上限", "cap 网格"),
             note="cap 实测只降收益（2.88 / 2.76 / 2.62），未试风险平价 / IC 加权"),
        # ---- 组合参数（进 DSR 的部分）
        dict(category="组合参数", choice="持仓宽度 K", value="K = min(10, 池宽/3)，下限 5",
             decided_on="全样本", in_dsr="是", evidence=_fmt("持仓宽度", "K"),
             note="K 是本项目最敏感维度（净值 0.52~6.83），K=10 是容量与集中度的折中而非最优"),
        dict(category="组合参数", choice="funding 惩罚 λ", value="1.0",
             decided_on="全样本", in_dsr="是", evidence=_fmt("lambda", "λ"),
             note="λ=1 是平衡点不是最优点"),
        dict(category="组合参数", choice="调仓频率", value="3 日",
             decided_on="全样本", in_dsr="是", evidence=_fmt("freq", "频率"),
             note="1D / 3D / 7D 三档"),
        dict(category="组合参数", choice="buffer 倍数", value="2.0（gate = ceil(K×2) = 20）",
             decided_on="全样本", in_dsr="是", evidence="buffer 3 档 + 0.25 步长细网格（C.2）",
             note="阶梯效应：2.00 档 2.900 vs 2.25 档 2.249"),
        # ---- 成本与收益口径
        dict(category="成本假设", choice="单边成本", value="4bp taker + 5bp 滑点 = 9bp",
             decided_on="先验", in_dsr="是", evidence=_fmt("成本假设", "成本"),
             note="来自 Binance 公开费率 + 保守滑点；3~9bp 全扫过"),
        dict(category="收益口径", choice="日收益分解", value="gap（旧仓）+ intra（新仓）",
             decided_on="先验", in_dsr="否", evidence="与 close→close 数学等价，逐位核对",
             note="修复前用 open→next-open 会得 5.74，属实现错误而非自由度"),
        # ---- 时间窗
        dict(category="时间窗", choice="回测起点", value=cfg.START,
             decided_on="先验", in_dsr="否", evidence=_fmt("起点", "起点"),
             note="数据可得性决定；起点挪动使净值 0.585~2.900（4.95x），是最强的时间依赖"),
        dict(category="时间窗", choice="诊断期切线", value=cfg.OOS_START,
             decided_on="全样本后被观察", in_dsr="否",
             evidence="切线 5 档敏感性见 oos_cut.csv",
             note="切线位置本身从未被检验，且诊断期在研究过程中被反复观察"),
        # ---- 检验口径
        dict(category="检验口径", choice="HAC 滞后", value="Newey-West lag 5",
             decided_on="先验", in_dsr="否", evidence="10 / 21 / 63 已测（A.5）",
             note="三档方向一致，t 不降反升"),
        dict(category="检验口径", choice="FDR 水平", value="q < 0.05 与 q < 0.10 双报",
             decided_on="先验", in_dsr="否", evidence="两档都披露：28 / 30 个过",
             note="双报可避免「只挑过的那个水平」"),
        dict(category="检验口径", choice="bootstrap 块长", value="21（10 / 42 已测）",
             decided_on="先验", in_dsr="否", evidence="三档块长结果一致（A.5 / A.6）",
             note="stationary bootstrap，平均块长 21"),
        dict(category="检验口径", choice="多重检验候选集", value="48 组（λ × freq × buffer）",
             decided_on="全样本", in_dsr="是", evidence="RC / SPA / PBO 都建在这 48 组上",
             note="候选集的边界由研究者划定，PBO 0.652 只在这一集合内成立"),
    ]
    df = pd.DataFrame(rows)
    df.to_csv(RIGOR / "design_freedom.csv", index=False, encoding="utf-8-sig")

    n_no = int((df["in_dsr"] == "否").sum())
    n_full = int((df["decided_on"] == "全样本").sum() + (df["decided_on"] == "全样本后被观察").sum())
    print(f"  [freedom] 结构选择 {len(df)} 条：{n_no} 条未进 DSR，{n_full} 条由全样本决定")
    return df


# ---------------------------------------------------------------- 2. DSR 结构敏感性
def dsr_struct() -> pd.DataFrame:
    s = pd.read_csv(FINAL / "summary.csv").iloc[0]
    nav = pd.read_csv(FINAL / "nav.csv", index_col=0, parse_dates=True)["net_ret"].astype(float)
    sr_ann, T = float(s["sharpe"]), len(nav)
    skew, exk = float(nav.skew()), float(nav.kurt())

    led = pd.read_csv(RIGOR / "trials_ledger.csv", encoding="utf-8-sig")
    base_n = int(led.loc[led["group"] == "合计", "count"].iloc[0])

    rows = []
    for k in range(0, 9):
        n = base_n * (2 ** k)
        dsr, sr0 = _dsr(n, sr_ann, T, skew, exk)
        # Bonferroni：α=0.05 双侧，t 临界值随 N 变，换算成年化 Sharpe 门槛
        t_crit = _ppf(1 - 0.025 / n)
        rows.append({
            "k_structural_choices": k,
            "n_effective": n,
            "sr_expected_max_ann": sr0 * math.sqrt(365),
            "dsr": dsr,
            "bonferroni_sr_ann": t_crit / math.sqrt(T) * math.sqrt(365),
        })
    df = pd.DataFrame(rows)
    df.to_csv(RIGOR / "dsr_struct.csv", index=False, encoding="utf-8-sig")

    d0 = df.loc[0, "dsr"]
    d8 = df.loc[8, "dsr"]
    print(f"  [freedom] DSR 结构敏感性：k=0（N={base_n}）DSR {d0:.3f} → k=8（N={base_n * 256}）DSR {d8:.3f}")
    return df


# ---------------------------------------------------------------- 3. 诊断期切线敏感性
def oos_cut() -> pd.DataFrame:
    """把诊断期起点前后挪动，看「诊断期很惨」这个结论是否只在一条切线成立。"""
    nav_df = pd.read_csv(FINAL / "nav.csv", index_col=0, parse_dates=True)
    nav = nav_df["nav"].astype(float)
    gross = nav_df["gross_ret"].astype(float)
    btc = nav_df["nav_btc"].pct_change().fillna(0.0)

    beta = gross.rolling(60).cov(btc) / btc.rolling(60).var()
    beta = beta.bfill()
    beta_r = beta * btc

    cuts = [pd.Timestamp(cfg.OOS_START) + pd.DateOffset(months=m) for m in (-6, -3, 0, 3, 6)]
    rows = []
    for c in cuts:
        c = pd.Timestamp(c)
        base = nav.index[nav.index < c][-1]
        seg_net = nav_df.loc[base:, "net_ret"].astype(float).iloc[1:]
        seg_g = gross.loc[base:].iloc[1:]
        if len(seg_g) < 30:
            continue
        L = np.log1p(seg_g).sum()
        Lb = np.log1p(beta_r.loc[base:].iloc[1:].clip(lower=-0.999)).sum()
        rows.append({
            "oos_start": c.date().isoformat(),
            "days": len(seg_g),
            "nav_end": float(nav.iloc[-1]),
            "segment_net_ret": float(nav.iloc[-1] / nav.loc[base] - 1.0),
            "segment_sharpe_arith": float(seg_net.mean() / seg_net.std(ddof=1) * math.sqrt(365)),
            "gross_log": float(L),
            "beta_log": float(Lb),
            "beta_share": float(Lb / L) if L != 0 else np.nan,
            # 占比只在同号时读作「β 承担了多少比例的毛损益」；异号说明残差在抵消，占比无意义
            "beta_share_valid": bool(L * Lb > 0),
            "mean_beta": float(beta.loc[base:].mean()),
        })
    df = pd.DataFrame(rows)
    df.to_csv(RIGOR / "oos_cut.csv", index=False, encoding="utf-8-sig")

    lo = df["segment_net_ret"].min()
    hi = df["segment_net_ret"].max()
    print(f"  [freedom] 诊断期切线 {len(df)} 档：段内净收益 {lo:+.2%} ~ {hi:+.2%}，"
          f"beta 占比 {df['beta_share'].min():.1%} ~ {df['beta_share'].max():.1%}")
    return df


def main() -> None:
    build_freedom()
    dsr_struct()
    oos_cut()


if __name__ == "__main__":
    main()
