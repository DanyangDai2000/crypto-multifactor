"""生成报告用图表（替代 Notion 中的 image.png 占位块）。

输出：artifacts/figures/*.png
数据全部来自 artifacts/ 下已落盘 CSV，不重跑回测。
"""
from __future__ import annotations

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from crypto_mf import config as cfg
from crypto_mf.paths import ARTIFACTS as ART

OUT = ART / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.edgecolor"] = "#D0D5DD"
plt.rcParams["axes.labelcolor"] = "#344054"
plt.rcParams["xtick.color"] = "#667085"
plt.rcParams["ytick.color"] = "#667085"
plt.rcParams["text.color"] = "#101828"
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"
plt.rcParams["grid.color"] = "#EAECF0"
plt.rcParams["svg.fonttype"] = "none"

C_MAIN = "#1D4ED8"
C_ALT = "#B42318"
C_GRAY = "#98A2B3"
C_TEAL = "#0E9384"
C_AMBER = "#DC6803"


def save(fig, name: str) -> None:
    path = OUT / name
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    svg = path.with_suffix(".svg")
    fig.savefig(svg, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved {path} | {svg.stat().st_size/1024:.0f}KB")


# ---------------------------------------------------------------- 图1 universe
def fig_universe() -> None:
    d = pd.read_csv(ART / "stage0_data/universe/monthly_universe.csv")
    d["month_ts"] = pd.to_datetime(d["month"])
    sel = d[d["universe_flag"] == 1]
    width = sel.groupby("month_ts").size()

    sets = {m: set(g["symbol"]) for m, g in sel.groupby("month_ts")}
    months = sorted(sets)
    new_in, drop = [], []
    for i, m in enumerate(months):
        if i == 0:
            new_in.append(len(sets[m]))
            drop.append(0)
        else:
            prev = sets[months[i - 1]]
            new_in.append(len(sets[m] - prev))
            drop.append(len(prev - sets[m]))

    fig, axes = plt.subplots(2, 1, figsize=(10, 5.8), sharex=True,
                             gridspec_kw={"height_ratios": [1.25, 1]})
    ax = axes[0]
    ax.bar(width.index, width.values, width=20, color="#D1E0FB", label="生效池币数")
    ax.plot(months, new_in, color=C_MAIN, lw=1.4, marker="o", ms=2.6, label="当月新进入池")
    ax.plot(months, drop, color=C_ALT, lw=1.4, marker="o", ms=2.6, label="当月退出池")
    ax.axhline(30, color=C_GRAY, ls="--", lw=1.0)
    ax.set_ylabel("个数")
    ax.set_ylim(0, 42)
    ax.grid(axis="y", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper left")
    ax.set_title("PIT universe 是滚动池：每月约 1/4 成分被替换", fontsize=11, loc="left")

    ax = axes[1]
    reason = d[d["exclude_reason"].notna() & (d["exclude_reason"] != "")]
    name_map = {"too_short": "上市不足 180 天", "zero_volume": "近 30 日零成交",
                "high_missing": "K 线缺失严重"}
    pv = reason.pivot_table(index="month_ts", columns="exclude_reason", values="symbol",
                            aggfunc="count").fillna(0)
    bottom = pd.Series(0.0, index=pv.index)
    palette = {"too_short": "#D1E0FB", "zero_volume": C_TEAL, "high_missing": C_AMBER}
    for c in ["too_short", "zero_volume", "high_missing"]:
        if c in pv:
            ax.bar(pv.index, pv[c], width=20, bottom=bottom, color=palette[c],
                   label=name_map.get(c, c))
            bottom = bottom + pv[c]
    ax.set_ylabel("剔除币数")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.grid(axis="y", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper left")
    fig.tight_layout()
    save(fig, "fig1_universe.png")


# ---------------------------------------------------------------- 图2 因子 IC
def fig_factor_ic() -> None:
    df = pd.read_csv(ART / "stage1_factor/factor_summary.csv")
    df = df.sort_values("ic_mean", ascending=True)
    colors = []
    for f in df["factor"]:
        if f.startswith(("parkinson", "vol_", "downside_vol")):
            colors.append(C_MAIN)
        elif f.startswith(("amihud", "volume", "quote_volume")):
            colors.append(C_TEAL)
        elif f.startswith(("funding", "fund_")):
            colors.append(C_GRAY)
        else:
            colors.append("#B2B8C2")

    fig, axes = plt.subplots(1, 2, figsize=(12, 6.2), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    ax.barh(df["factor"], df["ic_mean"], color=colors, height=0.72)
    ax.axvline(0, color="#344054", lw=0.8)
    ax.set_xlabel("日频 Rank IC 均值（方向已对齐）")
    ax.grid(axis="x", lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=7.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("37 个因子：IC 大小与所属族", fontsize=10.5, loc="left")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=C_MAIN),
        plt.Rectangle((0, 0), 1, 1, color=C_TEAL),
        plt.Rectangle((0, 0), 1, 1, color="#B2B8C2"),
        plt.Rectangle((0, 0), 1, 1, color=C_GRAY),
    ]
    ax.legend(handles, ["波动率族", "流动性族", "动量 / 反转 / 其他", "funding 族"],
              frameon=False, fontsize=8, loc="lower right")

    ax = axes[1]
    dec = pd.read_csv(ART / "stage1_factor/factor_decay.csv")
    pick = {
        "parkinson_30d": (C_MAIN, "-", 2.0),
        "vol_30d": ("#4F7CF7", "-", 1.6),
        "downside_vol_30d": ("#7DA2FA", "--", 1.6),
        "amihud_60d": (C_TEAL, "-", 1.6),
        "ret_1d": (C_ALT, "-.", 1.6),
    }
    xs = [1, 3, 7, 14]
    for f, (c, ls, lw) in pick.items():
        row = dec[dec["factor"] == f].iloc[0]
        ys = [row[f"ic_{x}d"] for x in xs]
        ax.plot(xs, ys, color=c, ls=ls, lw=lw, marker="o", ms=4, label=f)
    ax.axhline(0, color="#344054", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xlabel("持有期（交易日）")
    ax.set_ylabel("IC")
    ax.grid(lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("IC 随持有期衰减：低波族增强，短期反转消散", fontsize=10.5, loc="left")
    fig.tight_layout()
    save(fig, "fig2_factor_ic.png")


# ---------------------------------------------------------------- 图3 净值
def fig_nav() -> None:
    df = pd.read_csv(ART / "stage2_portfolio/baseline/nav.csv", index_col=0, parse_dates=True).iloc[::7]
    fin = pd.read_csv(ART / "stage2_portfolio/final/nav.csv", index_col=0, parse_dates=True).iloc[::7]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.plot(df.index, df["nav_btc"], color=C_GRAY, lw=1.3, ls="--", label=f"BTC 买入持有（{df['nav_btc'].iloc[-1]:.2f}x）")
    ax.plot(df.index, fin["nav"], color=C_MAIN, lw=2.0, label=f"定型组合（{fin['nav'].iloc[-1]:.2f}x）")
    ax.plot(df.index, df["nav_liquidity_topk"], color=C_TEAL, lw=1.3, label=f"流动性 TopK 等权（{df['nav_liquidity_topk'].iloc[-1]:.2f}x）")
    ax.plot(df.index, df["nav_universe_equal"], color=C_ALT, lw=1.3, label=f"同池等权（{df['nav_universe_equal'].iloc[-1]:.2f}x）")
    ax.set_yscale("log")
    ax.set_yticks([0.1, 0.3, 1, 3, 10])
    ax.set_yticklabels(["0.1x", "0.3x", "1x", "3x", "10x"])
    ax.axvline(pd.Timestamp(cfg.OOS_START), color=C_AMBER, ls=":", lw=1.5)
    ax.annotate("后段诊断期起点", xy=(pd.Timestamp(cfg.OOS_START) + pd.Timedelta(days=14), 6.0),
                fontsize=8.5, color=C_AMBER)
    ax.set_ylabel("净值（对数坐标）")
    ax.grid(lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0, -0.13), ncol=2)
    ax.set_title("定型组合与三个基准：跑赢横截面基准，未跑赢 BTC", fontsize=11, loc="left")
    save(fig, "fig3_nav.png")


# ---------------------------------------------------------------- 图4 回撤
def fig_drawdown() -> None:
    fin = pd.read_csv(ART / "stage2_portfolio/final/nav.csv", index_col=0, parse_dates=True).iloc[::7]
    tr = pd.read_csv(ART / "tradable/nav.csv", index_col=0, parse_dates=True).iloc[::7]
    ema = tr["P2 平滑版 base100 ema15"]
    dd_full = fin["nav"] / fin["nav"].cummax() - 1
    dd_ema = ema / ema.cummax() - 1

    fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax = axes[0]
    ax.plot(fin.index, fin["nav"], color=C_GRAY, lw=1.2, label="原定型（满仓）")
    ax.plot(ema.index, ema, color=C_MAIN, lw=1.8, label="现金仓位层 ema15")
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 3, 5])
    ax.set_yticklabels(["1x", "2x", "3x", "5x"])
    ax.minorticks_off()
    ax.set_ylim(0.8, 8)
    ax.set_ylabel("净值（对数）")
    ax.grid(lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("现金仓位层：把回撤从 -81.97% 压到 -31.32%，净值几乎不变", fontsize=11, loc="left")

    ax = axes[1]
    ax.fill_between(dd_full.index, dd_full * 100, 0, color=C_GRAY, alpha=0.55, label="原定型回撤")
    ax.fill_between(dd_ema.index, dd_ema * 100, 0, color=C_MAIN, alpha=0.55, label="ema15 回撤")
    ax.set_ylabel("回撤 %")
    ax.set_ylim(-95, 2)
    ax.grid(lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.tight_layout()
    save(fig, "fig4_drawdown.png")


def main() -> None:
    fig_universe()
    fig_factor_ic()
    fig_nav()
    fig_drawdown()
    print("  ✓ 四张图已写入 artifacts/figures/")


if __name__ == "__main__":
    main()
