"""Extended-feature study: does a wider Alpha158-style set fix h10's instability?

Isolated from the production ledger exactly like ``buffer_study.py``: every run
writes to ``outputs/feature_study``, never to ``outputs/research``, so the frozen
twelve are read but never rewritten.

The acceptance thresholds are defined here, in code, before any run. They come
from ``reports/FEATURE_STUDY_PLAN.md`` and were written before the first
training started — a study whose verdict is chosen after seeing the numbers is
not a test.

Usage::

    python scripts/feature_study.py --check     # budget + plan only, trains nothing
    python scripts/feature_study.py             # runs the variants
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import tomllib

from quant_stock.features import FEATURE_SETS
from quant_stock.research import OUTPUT, read_json, run_research, write_json

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "outputs" / "feature_study"
PRODUCTION_LEDGER = OUTPUT / "experiment_ledger.jsonl"
BUDGET = 24

#: Each variant is one budget unit. Kept to three so that two remain untouched
#: for whatever the results raise — see the reserve rule in the plan.
VARIANTS = [
    ("base", "对照组：重构后的 h10，应与冻结产物的读数一致"),
    ("extended", "扩特征：15 个基础 + 22 个 Alpha158 风格特征"),
    ("extended_core", "扩特征子集：去掉 120 日长窗口，检验改善是否依赖最长记忆"),
]

#: Which columns ``extended_core`` keeps. Dropping the 120-session window is the
#: single change most likely to matter: it is what makes a suspension costly, and
#: it is the least-supported feature given 24 quarterly folds.
CORE_DROP = {"ret_120", "return_risk_60", "max_gap_60", "min_gap_60",
             "volatility_60", "volume_ratio_60"}


def _started_in(path: Path) -> int:
    if not path.exists():
        return 0
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return sum(row.get("event") == "started" for row in rows)


def production_started() -> int:
    """Budget units already spent, across the production and study ledgers.

    Reading only ``outputs/research/experiment_ledger.jsonl`` reports 15 and
    misses the three ``buffer_study`` runs, which came out of the same 24-unit
    budget. ``buffer_study.py`` made the identical mistake and printed 15 while
    spending 18; the real remaining allowance is 6, not 9.
    """
    total = _started_in(PRODUCTION_LEDGER)
    # Study runs live one or two levels down (outputs/<study>/<variant>/ledger),
    # so match at any depth and skip the production tree, which is already
    # counted above.
    production = OUTPUT.resolve()
    for ledger in sorted((ROOT / "outputs").rglob("experiment_ledger.jsonl")):
        if ledger.resolve() == PRODUCTION_LEDGER.resolve():
            continue
        if production in ledger.resolve().parents:
            continue
        total += _started_in(ledger)
    return total


def acceptance(choice: dict, folds: pd.DataFrame) -> dict:
    """Verdict against thresholds fixed before the first run.

    Two criteria, both required, both about *stability* rather than headline
    return — the reason h10 was not accepted is that its excess came from three
    quarters, not that the total was small.
    """
    excess = pd.to_numeric(folds.get("excess_total_return"), errors="coerce").dropna()
    quarters = int(len(excess))
    mean = float(excess.mean()) if quarters else float("nan")
    std = float(excess.std(ddof=1)) if quarters > 1 else float("nan")
    t_stat = float(mean / (std / quarters ** 0.5)) if quarters > 1 and std and std > 0 else float("nan")
    total = float(excess.sum()) if quarters else float("nan")
    # Dropping the two strongest quarters is the honesty test: h10 goes negative.
    if quarters > 2:
        trimmed = float(excess.sort_values(ascending=False).iloc[2:].sum())
    else:
        trimmed = float("nan")
    positive_share = float((excess > 0).mean()) if quarters else float("nan")

    criteria = {
        "t值>1.5": bool(pd.notna(t_stat) and t_stat > 1.5),
        "去掉最好2个季度后超额>0": bool(pd.notna(trimmed) and trimmed > 0),
    }
    passed = all(criteria.values())
    return {
        "quarters": quarters,
        "quarter_mean": mean, "quarter_std": std, "t_stat": t_stat,
        "quarter_sum": total, "trimmed_sum": trimmed,
        "positive_share": positive_share,
        "baseline_t_stat": 0.80, "baseline_trimmed_sum": -0.026,
        "criteria": criteria, "passed": passed,
        "verdict": "改善成立" if passed else "改善不成立",
        "headline_excess": choice.get("excess_total_return"),
        "headline_drawdown": choice.get("strategy_max_drawdown_net"),
        "headline_sharpe": choice.get("strategy_sharpe_no_risk_free"),
        "rank_ic": choice.get("rank_ic"),
    }


def variant_features(name: str) -> list[str]:
    if name == "base":
        return list(FEATURE_SETS["base"])
    if name == "extended":
        return list(FEATURE_SETS["extended"])
    return [column for column in FEATURE_SETS["extended"] if column not in CORE_DROP]


#: The frozen h10 experiment's last signal date. Pinning the panel to it removes
#: the drift that made a naive re-run disagree with the archived numbers: the
#: simulator runs one extra session to execute the final signal, so any bar
#: downloaded after the experiment was frozen changes its benchmark return while
#: leaving its drawdown untouched. Comparing three variants that each see a
#: different amount of fresh data would confound the feature change with that
#: drift, so all three use this cutoff.
PANEL_CUTOFF = "20261026"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="只核对预算与配置，不训练")
    args = parser.parse_args()

    base = tomllib.loads((ROOT / "config.toml").read_text(encoding="utf-8"))
    base = {**base, "end_date": PANEL_CUTOFF}
    started = production_started()
    print(f"[budget] 生产账本已用 {started}/{BUDGET}，本次申请 {len(VARIANTS)} 组，"
          f"完成后 {started + len(VARIANTS)}/{BUDGET}", flush=True)
    if started + len(VARIANTS) > BUDGET:
        raise SystemExit(f"预算不足：{started}+{len(VARIANTS)} 超过 {BUDGET}，研究停止，不写入任何实验。")

    for name, note in VARIANTS:
        columns = variant_features(name)
        print(f"  {name:14s} {len(columns):3d} 个特征 | {note}", flush=True)
    print(f"[panel] 行情截断到 {PANEL_CUTOFF}，与冻结实验最后预测日对齐", flush=True)
    if args.check:
        print("[check] 只做预算核对，未训练、未写入任何文件。", flush=True)
        return

    STUDY.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, note in VARIANTS:
        columns = variant_features(name)
        config = {**base, "research": {**base.get("research", {}), "feature_set": columns}}
        output = STUDY / name
        if (output / "summary.json").exists():
            print(f"[cache] {name} 已完成，跳过重复训练", flush=True)
            summary = read_json(output / "summary.json")
        else:
            print(f"[run] {name} features={len(columns)}", flush=True)
            summary = run_research(config, output_dir=output, only=["lightgbm15_h10"])
        choice = summary.get("selected_by_horizon", {}).get("10", {})
        artifact = Path(choice.get("artifact_dir", "")) / "fold_metrics.csv"
        folds = pd.read_csv(artifact) if artifact.exists() else pd.DataFrame()
        verdict = acceptance(choice, folds) if len(folds) else {"passed": None, "verdict": "无折叠数据"}
        rows.append({"variant": name, "note": note, "features": len(columns),
                     "experiment": choice.get("experiment_id"), **verdict})

    table = pd.DataFrame(rows)
    table.to_csv(STUDY / "comparison.csv", index=False, encoding="utf-8-sig")
    write_json(STUDY / "comparison.json", {
        "generated_at": pd.Timestamp.now().isoformat(),
        "production_started_before": started,
        "study_experiments": len(VARIANTS),
        "production_budget_after": started + len(VARIANTS),
        "scope": "仅 lightgbm15_h10；独立账本与目录，未改写一期 12 组产物",
        "acceptance_rule": "t值>1.5 且 去掉最好2个季度后超额>0；阈值在首轮训练前写死",
        "variants": rows,
    })
    printable = table[["variant", "features", "t_stat", "trimmed_sum", "headline_excess", "passed"]]
    print(printable.to_string(index=False), flush=True)
    print(f"\n[budget] 完成后累计 {started + len(VARIANTS)}/{BUDGET}", flush=True)


if __name__ == "__main__":
    main()
