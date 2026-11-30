"""仓位平滑实验 · 压掉 risk_on 档位的频繁切换与换手成本。

问题（来自 tradable.py 诊断）：
- base60 档 s_pos 只有 3 个取值（0.12/0.30/0.60），但 2236 天里有 328 天在换档（14.7%）
- 现金层把换手从 0.72%/日 推到 1.74%/日，总成本 2.90% → 7.02%
- DD 阶梯 lvl=1（0.7 倍）占 74.6% 天数，等于永久降杠杆 30%，且只切换 16 次

平滑方法（全部只用历史信息，无前视）：
1) ema    ：s_hat = EMA(s, span=N)
2) band   ：只有目标 s 与当前 s 差 ≥ δ 才换档
3) dwell  ：换档后至少保持 M 天不动
4) step   ：每 N 天重估一次，其余日子沿用
5) 组合   ：band + 去掉 DD 阶梯（DD 长期锁死 0.7，本身就在持续压仓位）

运行：PYTHONPATH=src .venv/bin/python -m crypto_mf.experiments.tradable_smooth
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from crypto_mf.data import loader as dl
from crypto_mf.paths import ARTIFACTS
from crypto_mf.experiments import tradable as T


def smooth_s(s: pd.Series, method: str, param: float) -> pd.Series:
    """对仓位序列做平滑；输入已 shift(1)，因此任何因果平滑都不引入前视。"""
    if method == "none":
        return s

    if method == "ema":
        return s.ewm(span=int(param), adjust=False).mean()

    if method == "band":
        out, cur = [], float(s.iloc[0])
        for v in s.values:
            if abs(v - cur) >= param:
                cur = v
            out.append(cur)
        return pd.Series(out, index=s.index)

    if method == "dwell":
        out, cur, hold = [], float(s.iloc[0]), int(param)
        left = 0
        for v in s.values:
            if left > 0:
                left -= 1
            elif abs(v - cur) > 1e-12:
                cur = float(v)
                left = hold
            out.append(cur)
        return pd.Series(out, index=s.index)

    if method == "step":
        n = int(param)
        arr = s.values.copy()
        for i in range(len(arr)):
            if i % n != 0:
                arr[i] = arr[i - i % n]
        return pd.Series(arr, index=s.index)

    raise ValueError(method)


def main():
    print("=" * 128)
    print("仓位平滑 · 压换手成本（选币层固定 K8 / cap15 / 3D；risk_on = 趋势+宽度+崩盘）")
    print("=" * 128)

    inp = T.build_inputs()
    kl = dl.load_klines()
    inp["_open"] = kl.pivot(index="date", columns="symbol", values="open").sort_index()
    inp["_fund"] = (dl.load_funding_daily()
                    .pivot(index="date", columns="symbol", values="funding_sum_1d")
                    .sort_index().fillna(0.0))

    t = T.build_targets(inp, max_k=8, weight_cap=0.15, group_cap=0.25)

    rows, navs = [], {}

    def run(tag, base, method, param, use_dd=True, vol=0.30):
        rf = T.build_risk_score(inp, base_level=base, use_trend=True,
                                use_breadth=True, use_crash=True)
        rf = rf.copy()
        rf["s_pos_raw"] = rf["s_pos"]
        rf["s_pos"] = smooth_s(rf["s_pos_raw"], method, param)
        res = T.run_engine(inp, t, risk=rf, use_dd=use_dd, vol_target=vol)
        row = T.metrics(res, tag)
        row["n_switch"] = int((rf["s_pos"].diff().abs() > 1e-9).sum())
        row["mean_s"] = float(rf["s_pos"].mean())
        row["method"], row["param"], row["base"], row["dd"] = method, param, base, use_dd
        rows.append(row)
        navs[tag] = res["nav"]
        return row

    # base100：推荐档（risk_on 已含降仓，不再乘 base）
    print("\n[base100] 平滑方法网格")
    run("none", 1.0, "none", 0)
    for n in (3, 5, 10, 20):
        run(f"ema{n}", 1.0, "ema", n)
    for d in (0.10, 0.20, 0.30):
        run(f"band{d:.2f}", 1.0, "band", d)
    for m in (5, 10, 20):
        run(f"dwell{m}", 1.0, "dwell", m)
    for n in (5, 7):
        run(f"step{n}", 1.0, "step", n)

    # 关键组合：band + 去掉 DD 阶梯
    run("band0.20 无DD", 1.0, "band", 0.20, use_dd=False)
    run("dwell5 无DD", 1.0, "dwell", 5, use_dd=False)
    run("band0.20 波动35 无DD", 1.0, "band", 0.20, use_dd=False, vol=0.35)

    # base60 对照（用户路线里的档位）
    print("\n[base60] 同样的平滑")
    run("base60 none", 0.6, "none", 0)
    run("base60 band0.20", 0.6, "band", 0.20)
    run("base60 band0.20 无DD", 0.6, "band", 0.20, use_dd=False)

    df = pd.DataFrame(rows)

    print("\n" + "=" * 128)
    print("结果（full 口径；换手含选币 + 仓位调整）")
    print("=" * 128)
    hdr = (f"  {'方案':<24s}{'换档次数':>9s}{'平均仓位':>9s}{'净值':>8s}{'年化':>8s}{'波动':>8s}"
           f"{'Sharpe':>7s}{'回撤':>9s}{'Calmar':>7s}{'换手/日':>8s}{'成本':>8s}{'封存':>9s}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for _, r in df.iterrows():
        print(f"  {r['label']:<24s}{int(r['n_switch']):>9d}{r['avg_exposure']:>9.1%}"
              f"{r['nav_end']:>8.3f}{r['ann_ret']:>8.2%}{r['ann_vol']:>8.2%}{r['sharpe']:>7.2f}"
              f"{r['max_dd']:>9.2%}{r['calmar']:>7.2f}{r['turnover_oneside']:>8.2%}"
              f"{r['total_cost']:>8.2%}{r['oos_ret']:>9.2%}")

    base_row = df[df["label"] == "none"].iloc[0]
    print(f"\n  基准 none：换手 {base_row['turnover_oneside']:.2%}/日、成本 {base_row['total_cost']:.2%}、"
          f"Sharpe {base_row['sharpe']:.2f}、回撤 {base_row['max_dd']:.2%}")

    # 效率前沿：成本下降幅度 vs Sharpe/回撤损失
    print("\n[效率判定] 以 none 为基准，找「成本降 ≥ 1pp 且 Sharpe 不降」的方案")
    cand = df[(df["label"] != "none") &
              (df["total_cost"] < base_row["total_cost"] - 0.01) &
              (df["sharpe"] >= base_row["sharpe"] - 0.02)]
    if cand.empty:
        print("  无满足条件的方案")
    else:
        for _, r in cand.iterrows():
            print(f"  ✓ {r['label']:<22s} 成本 {r['total_cost']:.2%}（{-r['total_cost']+base_row['total_cost']:.2f}pp↓）"
                  f" 换手 {r['turnover_oneside']:.2%}  Sharpe {r['sharpe']:.2f}  回撤 {r['max_dd']:.2%}"
                  f"  封存 {r['oos_ret']:.2%}")

    best = df.loc[df["calmar"].idxmax()]
    print(f"\n[Calmar 最优] {best['label']}：Calmar {best['calmar']:.2f}、Sharpe {best['sharpe']:.2f}、"
          f"回撤 {best['max_dd']:.2%}、成本 {best['total_cost']:.2%}、换手 {best['turnover_oneside']:.2%}")

    out = ARTIFACTS / "tradable"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "smoothing.csv", index=False)
    pd.DataFrame(navs).to_csv(out / "smoothing_nav.csv")
    print(f"\n[归档] {out}/smoothing.csv · smoothing_nav.csv")


if __name__ == "__main__":
    main()
