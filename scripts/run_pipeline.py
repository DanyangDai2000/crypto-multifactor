"""一键复现 pipeline：按报告阶段调度，只做调度，不含研究逻辑。

运行：
    .venv/bin/python scripts/run_pipeline.py                  # 报告阶段2~4
    .venv/bin/python scripts/run_pipeline.py --from-data      # 含阶段0/1（下载 + 因子全扫，很慢）
    .venv/bin/python scripts/run_pipeline.py --only 3         # 只跑报告阶段3
    .venv/bin/python scripts/run_pipeline.py --list           # 只打印链路
    .venv/bin/python scripts/run_pipeline.py --check          # 配置 + 数据完整性检查
    .venv/bin/python scripts/run_pipeline.py --with-beta      # 追加 4.13 beta 管理实测
    .venv/bin/python scripts/run_pipeline.py --with-sensitivity   # 阶段2 追加敏感性扫描

产物：logs/pipeline_<时间戳>/<序号>_<阶段>.log + summary.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from crypto_mf import config as cfg  # noqa: E402
from crypto_mf.paths import LOGS, PROCESSED, STAGE0  # noqa: E402

# report_stage: 报告阶段号；stage: run_stage.py 的阶段名
STEPS: List[Dict] = [
    {"report_stage": 0, "stage": "stage0_data", "heavy": True,
     "note": "清洗 / funding 日频 / 月度池 / 质量闸门"},
    {"report_stage": 1, "stage": "stage1_factor", "heavy": True,
     "note": "37 因子 × 13 项检测"},
    {"report_stage": 2, "stage": "stage2_portfolio", "heavy": False,
     "note": "基线 / λ / buffer / cap / 定型 + 成交明细"},
    {"report_stage": 3, "stage": "stage3_risk", "heavy": False,
     "note": "风控方案 + 八项审计"},
    {"report_stage": 4, "stage": "stage4_robustness", "heavy": False,
     "note": "稳健性 4-A~4-D"},
]
BETA_STEP = {"report_stage": 2, "stage": "beta_management", "heavy": True,
             "note": "4.13 beta 管理实测"}

DEFAULT_STAGES = [2, 3, 4]


def _banner(text: str, ch: str = "=") -> None:
    print(ch * 96)
    print(text)
    print(ch * 96)


def _select(stages: List[int], from_data: bool, with_beta: bool,
            with_sensitivity: bool) -> List[Dict]:
    picked = []
    for s in STEPS:
        if s["report_stage"] not in stages:
            continue
        if s["heavy"] and not from_data and s["report_stage"] in (0, 1):
            continue
        item = dict(s)
        if item["stage"] == "stage2_portfolio" and with_sensitivity:
            item["args"] = ["--with-sensitivity"]
        picked.append(item)
    if with_beta and 2 in stages:
        idx = next((i for i, s in enumerate(picked) if s["stage"] == "stage2_portfolio"), len(picked) - 1)
        picked.insert(idx + 1, dict(BETA_STEP))
    return picked


def _run_one(step: Dict, idx: int, out_dir: Path) -> Dict:
    script = ROOT / "scripts" / "run_stage.py"
    log_path = out_dir / f"{idx:02d}_{step['stage']}.log"
    cmd = [sys.executable, "-W", "ignore", str(script), step["stage"], *step.get("args", [])]
    t0 = time.time()

    print(f"\n▶ [{idx:02d}] 报告阶段{step['report_stage']} · {step['stage']}  —  {step['note']}")
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            lf.write(line)
            print("  " + line.rstrip("\n"))
        code = proc.wait()

    secs = time.time() - t0
    status = "ok" if code == 0 else f"fail({code})"
    print(f"  {'✓' if code == 0 else '✗'} {status}  用时 {secs:.1f}s  "
          f"日志 {log_path.relative_to(ROOT)}")
    return {"stage": step["stage"], "report_stage": step["report_stage"], "status": status,
            "seconds": round(secs, 1), "log": str(log_path.relative_to(ROOT)),
            "note": step["note"]}


def _data_check() -> bool:
    need = {
        "klines_daily": PROCESSED / "klines_daily.csv",
        "funding_daily": PROCESSED / "funding_daily.csv",
        "monthly_universe": STAGE0 / "universe" / "monthly_universe.csv",
    }
    ok = True
    print("数据完整性：")
    for name, p in need.items():
        exists = p.exists()
        size_mb = p.stat().st_size / 1e6 if exists else 0.0
        flag = "✓" if exists and size_mb > 0.1 else "✗"
        if flag == "✗":
            ok = False
        print(f"  {flag} {name:18s} {size_mb:8.1f} MB  {p.relative_to(ROOT)}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description="一键复现 pipeline（报告阶段2~4 默认）")
    ap.add_argument("--only", type=str, default=None, help="只跑指定报告阶段，逗号分隔，如 3 或 2,3")
    ap.add_argument("--from-data", action="store_true", help="包含阶段0/1 的重步骤")
    ap.add_argument("--with-beta", action="store_true", help="追加报告 4.13 的 beta 管理实测")
    ap.add_argument("--with-sensitivity", action="store_true", help="阶段2 追加 4.9/4.10 敏感性扫描")
    ap.add_argument("--list", action="store_true", help="只打印链路，不执行")
    ap.add_argument("--check", action="store_true", help="只做配置与数据检查")
    args = ap.parse_args()

    stages = [int(x) for x in args.only.split(",")] if args.only else DEFAULT_STAGES
    steps = _select(stages, args.from_data, args.with_beta, args.with_sensitivity)

    _banner("crypto-multifactor · 一键复现 pipeline")
    print(cfg.summary())
    print()

    if args.check:
        ok_cfg = not cfg.warnings
        ok_data = _data_check()
        print(f"\n配置：{'✓ 无回落' if ok_cfg else '⚠ 有回落，见上方 warnings'}")
        print(f"数据：{'✓ 完整' if ok_data else '✗ 缺文件，需先 --from-data'}")
        return 0 if (ok_cfg and ok_data) else 1

    print(f"执行链路（报告阶段 {stages}）：")
    for i, s in enumerate(steps, 1):
        extra = " " + " ".join(s.get("args", [])) if s.get("args") else ""
        print(f"  {i:02d}. 报告阶段{s['report_stage']} · {s['stage']:<18s}{extra:24s}{s['note']}")
    if args.list:
        return 0
    if not steps:
        print("\n没有匹配的步骤。")
        return 1

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = LOGS / f"pipeline_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n日志目录：{out_dir.relative_to(ROOT)}")

    records = []
    t_all = time.time()
    for i, step in enumerate(steps, 1):
        rec = _run_one(step, i, out_dir)
        records.append(rec)
        if rec["status"] != "ok":
            print(f"\n✗ 在 {step['stage']} 中断，后续步骤未执行。")
            break

    total = time.time() - t_all
    _banner("汇总", "-")
    print(f"  {'报告阶段':<10s}{'阶段':<22s}{'状态':<12s}{'耗时':>9s}")
    print("  " + "-" * 70)
    for r in records:
        print(f"  {('阶段' + str(r['report_stage'])):<10s}{r['stage']:<22s}{r['status']:<12s}{r['seconds']:>8.1f}s")
    all_ok = all(r["status"] == "ok" for r in records) and len(records) == len(steps)
    print(f"\n  {'全部通过' if all_ok else '存在失败'}；总耗时 {total / 60:.1f} 分钟")

    summary = {
        "timestamp": ts,
        "config_digest": cfg.digest(),
        "config_label": cfg.LABEL,
        "config_warnings": cfg.warnings,
        "report_stages": stages,
        "steps_total": len(steps),
        "all_ok": all_ok,
        "total_seconds": round(total, 1),
        "records": records,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  记录：{(out_dir / 'summary.json').relative_to(ROOT)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
