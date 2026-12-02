"""期望值闸门：报告主链上的每个数字都必须能从产物独立重算。

为什么需要这一层
----------------
`tests/test_backtest_reproducibility.py` 只钉了 3 个值，且是硬编码在测试里；
报告正文引用的其余 10 个数字（年化、换手、成本、funding、诊断期、持仓数……）
没有任何机器可检查的锚点。第三方拿到项目后，唯一能确认的是「作者说他对」。

本模块把 `config/expected_values.json` 作为唯一出处，做了两件事：

1. **重算**：从 `artifacts/stage2_portfolio/final/nav.csv` 的日收益独立重算指标，
   刻意不调用 `crypto_mf.utils.metrics`——如果被测代码本身有 bug，
   调用它只会让两边以同样的方式错，验不出问题。
2. **对照**：逐项与 json 里的 `value` 比，容差写在 json 里，不由代码决定。

`group="chain"` 的项秒级完成（默认）；`group="audit"` 的项依赖已跑完的
audit 链产物（walk-forward / DSR），加 `--with-audit` 才检查。

运行：
    .venv/bin/python scripts/verify.py expected
    .venv/bin/python scripts/verify.py expected --with-audit
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from crypto_mf import config as cfg
from crypto_mf.paths import ROOT, STAGE2

EXPECT_FILE = ROOT / "config" / "expected_values.json"
NAV_FILE = STAGE2 / "final" / "nav.csv"
SUMMARY_FILE = STAGE2 / "final" / "summary.csv"
WF_FILE = ROOT / "artifacts" / "rigor" / "walkforward_summary.csv"
NESTED_FILE = ROOT / "artifacts" / "dd_audit" / "wf2_summary.csv"
TRIALS_FILE = ROOT / "artifacts" / "rigor" / "trials2.csv"
LEDGER_FILE = ROOT / "artifacts" / "rigor" / "trials_ledger.csv"
OVERFIT_FILE = ROOT / "artifacts" / "rigor" / "overfit" / "rc_spa.csv"
PBO_FILE = ROOT / "artifacts" / "rigor" / "overfit" / "pbo.csv"
BETA_FILE = ROOT / "artifacts" / "report_tables" / "beta_attr_summary.csv"
FREEDOM_FILE = ROOT / "artifacts" / "rigor" / "design_freedom.csv"
DSR_STRUCT_FILE = ROOT / "artifacts" / "rigor" / "dsr_struct.csv"
OOS_CUT_FILE = ROOT / "artifacts" / "rigor" / "oos_cut.csv"
BLOCKS_FILE = ROOT / "artifacts" / "report_tables" / "factor_blocks.csv"
REPORT_DIR = ROOT / "artifacts" / "verify"

PERIODS_PER_YEAR = 365


@dataclass
class Row:
    key: str
    label: str
    expect: float
    actual: float
    tol: float
    unit: str
    source: str
    group: str
    expect_text: str = ""
    actual_text: str = ""

    @property
    def diff(self) -> float:
        return self.actual - self.expect

    @property
    def ok(self) -> bool:
        if np.isnan(self.actual):
            return False
        return abs(self.diff) <= self.tol + 1e-12


def load_spec() -> dict:
    with open(EXPECT_FILE, encoding="utf-8") as f:
        return json.load(f)


def recompute_chain() -> Dict[str, float]:
    """从日频产物重算主链指标。不使用项目内的 metrics，避免同错同过。"""
    nav_df = pd.read_csv(NAV_FILE, index_col=0, parse_dates=True)
    nav = nav_df["nav"].astype(float)
    net = nav_df["net_ret"].astype(float)

    out: Dict[str, float] = {}
    out["nav_end"] = float(nav.iloc[-1])
    out["total_ret"] = float(nav.iloc[-1] / nav.iloc[0] - 1.0)
    years = len(nav) / PERIODS_PER_YEAR
    out["ann_ret"] = float(nav.iloc[-1] ** (1.0 / years) - 1.0)
    sd = net.std(ddof=1)
    out["ann_vol"] = float(sd * np.sqrt(PERIODS_PER_YEAR))
    out["sharpe"] = float(net.mean() / sd * np.sqrt(PERIODS_PER_YEAR))
    out["max_dd"] = float((nav / nav.cummax() - 1.0).min())
    out["turnover_oneside"] = float(nav_df["turnover_2side"].mean() / 2.0)
    out["total_cost"] = float(nav_df["cost"].sum())
    out["total_funding"] = float(nav_df["funding_pnl"].sum())

    # 诊断期基期必须是封存期起点之前最后一个交易日——否则会漏掉 2025 首个交易日
    base = nav.index[nav.index < pd.Timestamp(cfg.OOS_START)][-1]
    out["oos_ret"] = float(nav.iloc[-1] / nav.loc[base] - 1.0)

    # 诊断期 Sharpe / 回撤：只用段内 669 个交易日，与 periods/oos.csv 同源
    oos_net = net[net.index >= pd.Timestamp(cfg.OOS_START)]
    oos_nav = nav[nav.index >= pd.Timestamp(cfg.OOS_START)]
    out["oos_sharpe"] = float(oos_net.mean() / oos_net.std(ddof=1) * np.sqrt(PERIODS_PER_YEAR))
    out["oos_dd"] = float((oos_nav / oos_nav.cummax() - 1.0).min())

    s = pd.read_csv(SUMMARY_FILE).iloc[0]
    for k in ("n_trades", "n_trade_days", "avg_holdings", "n_symbols_traded"):
        out[k] = float(s[k])
    return out


def recompute_audit() -> Dict[str, float]:
    """audit 链产物里的样本外指标。文件缺失时返回 nan，由调用方判 FAIL 并提示先跑 audit。

    口径：报告 6.7 的样本外 Sharpe 一律用「丢首日」——BTC 基准的市值序列首日有大跳变，
    含首日会把 BTC Sharpe 抬到 39 以上，无法与策略同表比较。三列同源才可比。
    """
    out: Dict[str, float] = {}
    if WF_FILE.exists():
        s = pd.read_csv(WF_FILE).iloc[0]
        key = "oos_sharpe_drop_first" if "oos_sharpe_drop_first" in s else "oos_sharpe"
        out["oos_sharpe_wf"] = float(s[key])
    if NESTED_FILE.exists():
        s = pd.read_csv(NESTED_FILE, encoding="utf-8-sig").iloc[0]
        key = "sharpe_drop_first" if "sharpe_drop_first" in s else "sharpe"
        out["oos_sharpe_nested"] = float(s[key])
    if TRIALS_FILE.exists():
        out["dsr"] = float(pd.read_csv(TRIALS_FILE).iloc[0]["dsr"])
    if LEDGER_FILE.exists():
        led = pd.read_csv(LEDGER_FILE, encoding="utf-8-sig")
        out["n_trials"] = float(led.loc[led["group"] == "合计", "count"].iloc[0])
    if OVERFIT_FILE.exists():
        rc = pd.read_csv(OVERFIT_FILE, encoding="utf-8-sig").set_index("benchmark")
        out["rc_p_zero"] = float(rc.loc["zero", "rc_p"])
        out["rc_p_pool"] = float(rc.loc["pool", "rc_p"])
        out["spa_p_pool"] = float(rc.loc["pool", "spa_p_consistent"])
        out["rc_p_btc"] = float(rc.loc["btc", "rc_p"])
    if PBO_FILE.exists():
        out["pbo"] = float(pd.read_csv(PBO_FILE, encoding="utf-8-sig").iloc[0]["pbo"])
    if BETA_FILE.exists():
        b = pd.read_csv(BETA_FILE, encoding="utf-8-sig").set_index("segment")
        out["gross_log_full"] = float(b.loc["全样本", "port_log"])
        out["beta_share_full"] = float(b.loc["全样本", "beta_share"])
        out["beta_share_oos"] = float(b.loc["后段诊断期", "beta_share"])
    if FREEDOM_FILE.exists():
        fr = pd.read_csv(FREEDOM_FILE, encoding="utf-8-sig")
        out["n_design_choices"] = float(len(fr))
        out["n_choices_not_in_dsr"] = float((fr["in_dsr"] == "否").sum())
    if DSR_STRUCT_FILE.exists():
        ds = pd.read_csv(DSR_STRUCT_FILE, encoding="utf-8-sig").set_index("k_structural_choices")
        out["dsr_at_k8"] = float(ds.loc[8, "dsr"])
    if OOS_CUT_FILE.exists():
        oc = pd.read_csv(OOS_CUT_FILE, encoding="utf-8-sig").set_index("oos_start")
        out["oos_cut_oos_net"] = float(oc.loc[str(cfg.OOS_START), "segment_net_ret"])
        out["oos_cut_min_net"] = float(oc["segment_net_ret"].min())
        out["oos_cut_max_net"] = float(oc["segment_net_ret"].max())
        # 最早一档 = 文本主口径（2024-07 起，不切峰值、最长诊断段）
        out["oos_cut_primary_net"] = float(oc["segment_net_ret"].iloc[0])
    if BLOCKS_FILE.exists():
        fb = pd.read_csv(BLOCKS_FILE, encoding="utf-8-sig")
        top = fb.loc[fb["size"].idxmax()]
        out["n_factor_blocks"] = float(len(fb))
        out["largest_block_size"] = float(top["size"])
        out["largest_block_ic"] = float(top["mean_ic"])
    return out


def check(with_audit: bool = False) -> List[Row]:
    spec = load_spec()
    actual = recompute_chain()
    if with_audit:
        actual.update(recompute_audit())

    rows: List[Row] = []
    for v in spec["values"]:
        if v["group"] == "audit" and not with_audit:
            continue
        rows.append(
            Row(
                key=v["key"],
                label=v["label"],
                expect=float(v["value"]),
                actual=float(actual.get(v["key"], float("nan"))),
                tol=float(v["tol"]),
                unit=v["unit"],
                source=v["source"],
                group=v["group"],
            )
        )
    return rows


def check_config() -> List[Row]:
    """配置指纹与回测区间：不属于数值指标，但同属「这批结果由哪份输入产生」。"""
    spec = load_spec()["config"]
    nav = pd.read_csv(NAV_FILE, index_col=0, parse_dates=True)
    first, last = nav.index[0].date().isoformat(), nav.index[-1].date().isoformat()

    rows = [
        Row("config_digest", "配置指纹", float("nan"), float("nan"), 0.0, "text", "config", "config",
            expect_text=spec["digest"], actual_text=cfg.digest()),
        Row("start", "回测起点", float("nan"), float("nan"), 0.0, "date", "nav", "config",
            expect_text=spec["start"], actual_text=first),
        Row("end", "回测终点", float("nan"), float("nan"), 0.0, "date", "nav", "config",
            expect_text=spec["end"], actual_text=last),
        Row("n_days", "交易日数", float(spec["n_days"]), float(len(nav)), 0.0, "count", "nav", "config"),
    ]
    return rows


def _fmt(v: float, unit: str) -> str:
    if unit == "pct":
        return f"{v * 100:+.4f}%"
    if unit == "count":
        return f"{v:.0f}" if abs(v - round(v)) < 1e-9 else f"{v:.4f}"
    return f"{v:.6f}"


def render(rows: List[Row], cfg_rows: List[Row]) -> str:
    lines = [
        "| 指标 | 报告值 | 重算值 | 差 | 容差 | 判定 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in cfg_rows:
        et, at = r.expect_text, r.actual_text
        if r.unit == "count":
            et, at = f"{r.expect:.0f}", f"{r.actual:.0f}"
        lines.append(f"| {r.label} | {et} | {at} | — | 精确 | {'PASS' if et == at else 'FAIL'} |")
    for r in rows:
        lines.append(
            f"| {r.label} | {_fmt(r.expect, r.unit)} | {_fmt(r.actual, r.unit)} | "
            f"{r.diff:+.2e} | {r.tol:.1e} | {'PASS' if r.ok else 'FAIL'} |"
        )
    return "\n".join(lines)


def main(with_audit: bool = False) -> int:
    spec = load_spec()
    print(f"  期望值出处 {EXPECT_FILE.relative_to(ROOT)}")
    print(f"  {spec['label']}")

    cfg_rows = check_config()
    rows = check(with_audit=with_audit)

    cfg_bad = [r for r in cfg_rows if r.expect_text != r.actual_text]
    bad = [r for r in rows if not r.ok]
    for r in cfg_bad:
        print(f"  [FAIL] {r.label}: 期望 {r.expect_text} / 实际 {r.actual_text}")
    for r in bad:
        if np.isnan(r.actual):
            print(f"  [FAIL] {r.label}: 产物缺失，先跑 `run_stage.py audit`")
        else:
            print(f"  [FAIL] {r.label}: 期望 {r.expect:.6f} / 实际 {r.actual:.6f} / 差 {r.diff:+.2e}")

    n_pass = len(cfg_rows) - len(cfg_bad) + len(rows) - len(bad)
    n_all = len(cfg_rows) + len(rows)
    print(f"\n{render(rows, cfg_rows)}")
    print(f"\n  {n_pass}/{n_all} 项通过" + ("" if with_audit else "（audit 组未检查，加 --with-audit）"))

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    md = ["# 期望值闸门报告", "", f"配置：{spec['label']}", "", render(rows, cfg_rows), ""]
    (REPORT_DIR / "expected_report.md").write_text("\n".join(md), encoding="utf-8")
    payload = {
        "label": spec["label"],
        "n_pass": n_pass,
        "n_total": n_all,
        "with_audit": with_audit,
        "rows": [
            {
                "key": r.key,
                "label": r.label,
                "expect": r.expect,
                "actual": r.actual,
                "tol": r.tol,
                "unit": r.unit,
                "ok": bool(r.ok),
            }
            for r in rows
        ],
    }
    (REPORT_DIR / "expected_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"  报告 → {REPORT_DIR.relative_to(ROOT)}/expected_report.md")
    return 0 if not bad and not cfg_bad else 1


if __name__ == "__main__":
    import sys

    raise SystemExit(main(with_audit="--with-audit" in sys.argv))
