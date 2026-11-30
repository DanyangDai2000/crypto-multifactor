"""仓位平滑 · 第二轮：证伪 step 的相位运气 + 补确认机制。

第一轮暴露两个问题：
1) step7 净值 5.94 / Sharpe 1.25，但 step5 只有 2.21 / 0.72。
   step 的本质是「每 N 天采样一次」，采样起点决定相位；7 天 × 7 个相位里只要有一个好看，
   就很容易被误读成「周度重估有效」。必须把全部相位跑一遍看分布。
2) band（目标 s 与当前 s 差 ≥ δ 才换档）在 base100 完全失效：
   三档之间差 0.3，δ ≤ 0.3 永远触发，等价于没做。真要做滞回得在「档位判定」上加确认。

于是补两类方法：
- phase：step N 的第 p 个相位
- confirm：新档位必须连续出现 k 天才采纳（过滤抖动，但不改变档位本身）

运行：PYTHONPATH=src .venv/bin/python -m crypto_mf.experiments.tradable_smooth2
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from crypto_mf.data import loader as dl
from crypto_mf.paths import ARTIFACTS
from crypto_mf.experiments import tradable as T


def step_phase(s: pd.Series, n: int, phase: int = 0) -> pd.Series:
    """每 n 天采样一次，采样起点偏移 phase。"""
    arr = s.values.copy()
    for i in range(len(arr)):
        arr[i] = arr[i - ((i - phase) % n)]
    return pd.Series(arr, index=s.index)


def confirm(s: pd.Series, k: int) -> pd.Series:
    """新档位连续出现 k 天才采纳，否则维持旧档。"""
    out, cur = [], float(s.iloc[0])
    cand, cnt = None, 0
    for v in s.values:
        v = float(v)
        if abs(v - cur) < 1e-12:
            cand, cnt = None, 0
        else:
            if cand is not None and abs(v - cand) < 1e-12:
                cnt += 1
            else:
                cand, cnt = v, 1
            if cnt >= k:
                cur, cand, cnt = v, None, 0
        out.append(cur)
    return pd.Series(out, index=s.index)


def main():
    print("=" * 128)
    print("仓位平滑 · 第二轮（step 相位检验 + 档位确认）")
    print("=" * 128)

    inp = T.build_inputs()
    kl = dl.load_klines()
    inp["_open"] = kl.pivot(index="date", columns="symbol", values="open").sort_index()
    inp["_fund"] = (dl.load_funding_daily()
                    .pivot(index="date", columns="symbol", values="funding_sum_1d")
                    .sort_index().fillna(0.0))
    t = T.build_targets(inp, max_k=8, weight_cap=0.15, group_cap=0.25)

    rf0 = T.build_risk_score(inp, base_level=1.0, use_trend=True,
                             use_breadth=True, use_crash=True)
    s_raw = rf0["s_pos"]

    rows, navs = [], {}

    def run(tag, s_new, use_dd=True, vol=0.30):
        rf = rf0.copy()
        rf["s_pos"] = s_new
        res = T.run_engine(inp, t, risk=rf, use_dd=use_dd, vol_target=vol)
        row = T.metrics(res, tag)
        row["n_switch"] = int((s_new.diff().abs() > 1e-9).sum())
        row["mean_s"] = float(s_new.mean())
        rows.append(row)
        navs[tag] = res["nav"]
        return row

    run("none", s_raw)

    # ---------- step 相位检验 ----------
    print("\n[相位检验] step N 的全部相位（同一 N 下相位差异 = 纯运气）")
    for n in (5, 7):
        for p in range(n):
            run(f"step{n} phase{p}", step_phase(s_raw, n, p))

    # ---------- 确认机制 ----------
    print("\n[确认机制] 新档位连续 k 天才采纳")
    for k in (2, 3, 5, 8):
        run(f"confirm{k}", confirm(s_raw, k))
    for k in (2, 3):
        run(f"confirm{k} 无DD", confirm(s_raw, k), use_dd=False)

    # ---------- ema 细分 ----------
    print("\n[ema 细分]")
    for sp in (8, 12, 15):
        run(f"ema{sp}", s_raw.ewm(span=sp, adjust=False).mean())

    df = pd.DataFrame(rows)

    print("\n" + "=" * 128)
    print("结果")
    print("=" * 128)
    hdr = (f"  {'方案':<20s}{'换档':>6s}{'平均仓位':>9s}{'净值':>8s}{'年化':>8s}{'波动':>8s}"
           f"{'Sharpe':>7s}{'回撤':>9s}{'Calmar':>7s}{'换手/日':>8s}{'成本':>8s}{'封存':>9s}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for _, r in df.iterrows():
        print(f"  {r['label']:<20s}{int(r['n_switch']):>6d}{r['avg_exposure']:>9.1%}"
              f"{r['nav_end']:>8.3f}{r['ann_ret']:>8.2%}{r['ann_vol']:>8.2%}{r['sharpe']:>7.2f}"
              f"{r['max_dd']:>9.2%}{r['calmar']:>7.2f}{r['turnover_oneside']:>8.2%}"
              f"{r['total_cost']:>8.2%}{r['oos_ret']:>9.2%}")

    print("\n[相位分布] step 各 N 的 Sharpe 分布（判断 step 是否可信）")
    for n in (5, 7):
        sub = df[df["label"].str.startswith(f"step{n} ")]
        print(f"  step{n}: Sharpe {sub['sharpe'].min():.2f}~{sub['sharpe'].max():.2f}"
              f"（跨度 {sub['sharpe'].max()-sub['sharpe'].min():.2f}）、"
              f"净值 {sub['nav_end'].min():.2f}~{sub['nav_end'].max():.2f}"
              f"、均值 {sub['sharpe'].mean():.2f}")

    out = ARTIFACTS / "tradable"
    df.to_csv(out / "smoothing2.csv", index=False)
    pd.DataFrame(navs).to_csv(out / "smoothing2_nav.csv")
    print(f"\n[归档] {out}/smoothing2.csv · smoothing2_nav.csv")


if __name__ == "__main__":
    main()
