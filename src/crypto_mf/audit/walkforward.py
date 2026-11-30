"""尽调整改（P1）：把「模型族」也放进滚动选择的 walk-forward。

原 walk-forward 只在 λ / freq / buffer 三维（48 组）里滚动选参，因子集与 tail 权重
是全样本固定的。本脚本把 tail 权重（等价于因子集：0 = 只用低波双因子，0.5 = 加 tail）
也纳入滚动选择，构成 2×4×3×4 = 96 组的嵌套选择。

输出：artifacts/dd_audit/
  wf2_grid.csv        96 组全样本表现
  wf2_oos.csv         逐段选参记录
  wf2_summary.csv     OOS 汇总（与原 48 组对照）

运行：.venv/bin/python scripts/run_stage.py audit
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from crypto_mf import config as cfg
from crypto_mf.paths import ARTIFACTS
from crypto_mf.data import loader as dl
from crypto_mf.experiments.stage2_portfolio import baseline as s3
from crypto_mf.experiments.stage2_portfolio import funding_lambda as fl
from crypto_mf.experiments.stage2_portfolio import rebalance_buffer as rb
from crypto_mf.portfolio import backtest as bt
from crypto_mf.portfolio import construction as port

OUT = ARTIFACTS / "dd_audit"
OUT.mkdir(parents=True, exist_ok=True)

TAIL_W = [0.0, 0.5]
LAMS = [0.0, 0.5, 1.0, 2.0]
FREQS = [1, 3, 7]
BUFS = [1.0, 1.5, 2.0, 2.5]


def log(m: str = "") -> None:
    print(m, flush=True)


def main() -> None:
    log("=" * 90)
    log("walk-forward v2：tail 权重（因子集）× λ × freq × buffer 全部滚动选择")
    log("=" * 90)

    uni_map = dl.universe_by_month()
    dates = dl.trading_dates()
    alpha, _ = s3._build_alpha_factors()
    fund_30d = fl.build_funding_cost()
    fund_z = fl.xs_zscore_mad(fund_30d)

    alpha_lt = {k: v for k, v in alpha.items() if k != "tail_count_30d"}   # 低波双因子
    alpha_all = alpha                                                     # 低波 + tail

    rows, nets = [], {}
    total = len(TAIL_W) * len(LAMS) * len(FREQS) * len(BUFS)
    i = 0
    for tw, lam, fq, bm in itertools.product(TAIL_W, LAMS, FREQS, BUFS):
        i += 1
        a = alpha_lt if tw == 0.0 else alpha_all
        tg = rb.generate_targets(a, fund_z, uni_map, dates, lam, fq, bm)
        res = bt.run_backtest(port.build_positions(tg), dates)
        s = bt.summarize(res)
        key = f"tw{tw}_l{lam}_f{fq}_b{bm}"
        rows.append({"tail_w": tw, "lam": lam, "freq": fq, "buffer": bm,
                     "nav_end": float(res["nav"].iloc[-1]), "sharpe": s["sharpe"],
                     "max_dd": s["max_dd"], "turnover": s["avg_turnover_oneside"]})
        nets[key] = res["net_ret"]
        if i % 16 == 0:
            log(f"  {i}/{total} 组完成")

    grid = pd.DataFrame(rows).sort_values("sharpe", ascending=False)
    grid.to_csv(OUT / "wf2_grid.csv", index=False, encoding="utf-8-sig")
    log(f"  grid {len(grid)} 组：Sharpe {grid.sharpe.min():.3f}~{grid.sharpe.max():.3f}，"
        f"最优 {grid.iloc[0]['sharpe']:.3f}")

    net_df = pd.DataFrame(nets)
    net_df.index = pd.DatetimeIndex(dates)

    months = pd.Series(net_df.index.to_period("M")).drop_duplicates().sort_values().tolist()
    recs, parts = [], []
    for i in range(24, len(months), 6):
        test_months = months[i:i + 6]
        if not test_months:
            break
        train_mask = net_df.index.to_period("M") <= months[i - 1]
        tr = net_df[train_mask]
        if len(tr) < 250:
            continue
        shp = tr.mean() / tr.std() * np.sqrt(365)
        best = shp.idxmax()
        test_mask = net_df.index.to_period("M").isin(test_months)
        seg = net_df.loc[test_mask, best]
        parts.append(seg)
        recs.append({"train_end": str(months[i - 1]), "test_from": str(test_months[0]),
                     "test_to": str(test_months[-1]), "picked": best,
                     "train_sharpe": float(shp[best]),
                     "test_ret": float((1 + seg).prod() - 1),
                     "test_sharpe": float(seg.mean() / seg.std() * np.sqrt(365)) if seg.std() > 0 else np.nan})

    oos = pd.concat(parts)
    oos_nav = (1 + oos).cumprod()
    rec = pd.DataFrame(recs)
    rec.to_csv(OUT / "wf2_oos.csv", index=False, encoding="utf-8-sig")
    # 日收益单独落盘：报告 6.7 的 Sharpe 用「丢首日」口径（与 48 组 WF、定型满仓、BTC 同源），
    # 该口径只能用日收益复算，不能从 cumprod 后的净值反推。
    pd.DataFrame({"date": oos.index, "net_ret": oos.values}).to_csv(
        OUT / "wf2_oos_daily.csv", index=False, encoding="utf-8-sig"
    )

    dd = oos_nav / oos_nav.cummax() - 1
    _r = oos.iloc[1:]
    summ = pd.DataFrame([{
        "oos_from": str(oos.index[0].date()), "oos_to": str(oos.index[-1].date()),
        "n_days": len(oos), "nav_end": float(oos_nav.iloc[-1]),
        "sharpe": float(oos.mean() / oos.std() * np.sqrt(365)),
        "sharpe_drop_first": float(_r.mean() / _r.std() * np.sqrt(365)),
        "max_dd": float(dd.min()),
        "n_segments": len(rec),
        "distinct_picks": int(rec["picked"].nunique()),
        "most_common_pick": rec["picked"].mode().iloc[0],
        "most_common_share": float((rec["picked"] == rec["picked"].mode().iloc[0]).mean()),
    }])
    summ.to_csv(OUT / "wf2_summary.csv", index=False, encoding="utf-8-sig")
    log("\nOOS summary:")
    log(summ.round(4).to_string(index=False))
    log("\n逐段选参：")
    log(rec.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
