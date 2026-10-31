"""Re-apply the current screening rule to stored experiment results. Trains nothing.

The 12 frozen experiments were graded by ``research.py`` as it existed on
2026-10-27 00:32. That file has since changed: the data-completeness blocker
moved from ``stale_valuation_count`` to ``unsettled_valuation_count``. The
stored ``result.json`` files therefore carry a verdict that no current code
would reproduce, and anyone reading ``experiments.csv`` is reading a status the
project no longer stands behind.

Re-running ``research`` is not the fix. ``_fingerprint`` hashes the source bytes
of the engine modules, so every experiment now has a new key, and each one would
consume a unit of the 24-experiment budget before the run hit the limit and
aborted midway. This script instead recomputes the screening criteria from the
stored metrics and fold files, which is a change of grading code, not a new run.

It cannot verify the one criterion whose input the old artifacts never recorded
(``unsettled_valuation_count``). That is reported as unverified rather than
assumed to pass.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from quant_stock.research import OUTPUT, PROJECT_ROOT, research_gate

OUT = PROJECT_ROOT / "outputs" / "regrade"
# Metrics an old artifact never stored, so the current blocker cannot be checked
# from it. buffer0 is the independent re-run that can stand in for h10.
UNRECORDED = ("unsettled_valuation_count", "benchmark_unsettled_valuation_count")


def main() -> None:
    summary = json.loads((OUTPUT / "summary.json").read_text(encoding="utf-8"))
    quality = summary["data_quality"]
    experiments = pd.read_csv(OUTPUT / "experiments.csv")
    rows = []
    for record in experiments.itertuples():
        row = record._asdict()
        folds = pd.read_csv(Path(record.artifact_dir) / "fold_metrics.csv")
        graded = research_gate(row, quality, folds)
        stored = json.loads((Path(record.artifact_dir) / "result.json").read_text(encoding="utf-8"))
        unverified = [name for name in UNRECORDED if name not in stored]
        criteria = graded.get("criteria", {})
        rows.append({
            "experiment_id": record.experiment_id,
            "horizon": int(record.horizon),
            "stored_gate": stored.get("gate", {}).get("status"),
            "stored_reason": "; ".join(stored.get("gate", {}).get("reasons", [])),
            "current_gate": graded["status"],
            "criteria_total": len(criteria),
            "criteria_passed": sum(bool(v) for v in criteria.values()),
            "failed_criteria": "; ".join(k for k, v in criteria.items() if not v),
            "positive_quarters": float((folds["excess_total_return"] > 0).mean()),
            "unverified_inputs": "; ".join(unverified),
        })
    frame = pd.DataFrame(rows).sort_values(["criteria_passed", "experiment_id"], ascending=[False, True])
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / "regrade.csv", index=False, encoding="utf-8-sig")
    (OUT / "regrade.json").write_text(
        json.dumps({"generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
                    "note": ("用现行 research_gate 重新评定既存产物；没有训练、没有写入实验账本、"
                             "不改变冻结的筛选规则。旧产物未记录 unsettled_valuation_count，"
                             "该阻塞项无法核验。"),
                    "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(frame[["experiment_id", "stored_gate", "current_gate", "criteria_passed",
                 "positive_quarters", "failed_criteria"]].to_string(index=False))
    print("\n最接近通过：")
    best = frame.iloc[0]
    print(f"  {best.experiment_id}：{best.criteria_passed}/{best.criteria_total}，"
          f"唯一未通过 {best.failed_criteria}")
    print(f"无法核验的输入：{best.unverified_inputs or '无'}")


if __name__ == "__main__":
    main()
