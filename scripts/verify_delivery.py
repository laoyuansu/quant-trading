"""Audit real local research artifacts; synthetic fixtures are not sufficient."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tomllib

import joblib
import numpy as np
import pandas as pd

from quant_stock.data import PROJECT_ROOT, data_quality_summary
from quant_stock.research import _fingerprint, research_panel, write_json


def main() -> None:
    root = PROJECT_ROOT
    output = root / "outputs" / "research"
    checks: list[dict] = []

    def check(name: str, condition: bool, evidence: object) -> None:
        checks.append({"name": name, "passed": bool(condition), "evidence": evidence})

    def read(path: Path):
        return json.loads(path.read_text(encoding="utf-8"))

    config = tomllib.loads((root / "config.toml").read_text(encoding="utf-8"))
    quality = data_quality_summary()
    coverage = quality["coverage"]
    check("historical_cohort_files", coverage["available_symbols"] == coverage["selected_symbols"] == 60,
          coverage)
    check("download_hashes_and_execution_fields", not coverage["missing_symbols"] and not coverage["hash_mismatches"]
          and coverage["raw_price_missing_rows"] == 0 and coverage["status_missing_rows"] == 0, coverage)
    check("historical_membership_snapshot", quality["source_verified"], quality["cohort_definition"])
    panel, universe = research_panel(config)
    summary = read(output / "summary.json")
    check("current_data_and_code_match_artifacts", _fingerprint(panel) == summary["dataset"], summary["dataset"])
    experiments = pd.read_csv(output / "experiments.csv")
    ledger = [json.loads(line) for line in (output / "experiment_ledger.jsonl").read_text(encoding="utf-8").splitlines()]
    check("experiment_budget", sum(row["event"] == "started" for row in ledger) <= 24, {"started": sum(row["event"] == "started" for row in ledger)})
    complete = experiments.loc[experiments.status == "completed"]
    check("twelve_real_experiments", len(complete) == 12 and set(complete.horizon) == {5, 10, 20}
          and set(complete.model_kind) == {"momentum", "ridge", "lightgbm"}, complete[["experiment_id", "status"]].to_dict("records"))
    for experiment in complete.to_dict("records"):
        artifact = Path(experiment["artifact_dir"])
        if not artifact.resolve().is_relative_to((output / "experiments").resolve()):
            raise ValueError("Artifact path outside research experiments")
        result = read(artifact / "result.json")
        folds = pd.read_csv(artifact / "fold_metrics.csv")
        separated = (pd.to_datetime(folds.train_label_max) < pd.to_datetime(folds.valid_start)).all()
        separated &= (pd.to_datetime(folds.valid_label_max) < pd.to_datetime(folds.eval_start)).all()
        check(f"purged_windows:{experiment['experiment_id']}", bool(separated and len(folds) >= 4), {"folds": len(folds)})
        trades = pd.read_csv(artifact / "trades.csv")
        daily = pd.read_csv(artifact / "daily_returns.csv")
        timing = (pd.to_datetime(trades.date) > pd.to_datetime(trades.signal_date)).all()
        check(f"execution:{experiment['experiment_id']}", bool(timing and (daily.cash >= -.01).all()
              and np.isfinite(daily.net_return).all() and "benchmark_net_return" in daily),
              {"trades": len(trades), "daily_sessions": len(daily), "stale_valuations": result.get("stale_valuation_count"),
               "gate": result["gate"]["status"]})
        recomputed = float((1 + daily.net_return).prod() - 1)
        check(f"metrics:{experiment['experiment_id']}", abs(recomputed - result["strategy_total_return_net"]) < 1e-8,
              {"recomputed_total_return": recomputed})
    latest = pd.read_csv(output / "latest_candidates.csv", dtype={"symbol": str})
    check("latest_without_future_labels", not ({"target", "next_return", "label_end_date"} & set(latest.columns))
          and set(latest.horizon) == {5, 10, 20} and latest.score.notna().all()
          and pd.to_datetime(latest.signal_date).max() == panel.date.max(),
          {"rows": len(latest), "signal_date": str(latest.signal_date.max()), "horizons": sorted(latest.horizon.unique().tolist())})
    check("candidate_conditions_present", latest.entry_condition.notna().all() and latest.invalidation_condition.notna().all()
          and latest.risk_notes.notna().all(), "entry_condition / invalidation_condition / risk_notes")
    unsafe = latest.loc[(latest.research_gate != "passed") & latest.status.isin(["研究候选", "条件满足"])]
    check("failed_research_is_not_buy_signal", unsafe.empty, latest.groupby(["horizon", "status"]).size().to_dict().__str__())
    for horizon, choice in summary["selected_by_horizon"].items():
        subset = latest.loc[latest.horizon == int(horizon)]
        version = str(subset.model_version.iloc[0])
        model_path = output / "models" / f"{choice['experiment_id']}_{version}.joblib"
        metadata = read(model_path.with_suffix(".json"))
        model = joblib.load(model_path)  # Only our just-created trusted artifact.
        valid = hashlib.sha256(model_path.read_bytes()).hexdigest() == metadata["model_sha256"]
        valid &= model.horizon == int(horizon) and model.version == version
        valid &= pd.Timestamp(metadata["train_label_end"]) < pd.Timestamp(metadata["valid_dates"][0])
        valid &= pd.Timestamp(metadata["valid_label_end"]) <= pd.Timestamp(metadata["as_of"])
        check(f"saved_model:{horizon}", bool(valid), {"path": str(model_path), "version": version})
    snapshots = list((root / "outputs" / "paper" / "snapshots").glob("*.json"))
    check("immutable_forecast_snapshot", len(snapshots) >= 1 and all(isinstance(read(path).get("signals"), list) for path in snapshots), [str(path) for path in snapshots])
    replay = pd.read_csv(root / "outputs" / "paper" / "replay.csv")
    check("forward_replay_exists", len(replay) > 0 and {"original_status", "recorded_at", "is_actionable", "realized_return"}.issubset(replay.columns), replay.status.value_counts().to_dict())
    entries = pd.read_csv(output / "entry_checks.csv")
    check("opening_checks_preserve_forecast", len(entries) == len(latest) and {"entry_status", "checked_at", "status", "scope"}.issubset(entries.columns), entries.entry_status.value_counts().to_dict())
    report = {"status": "passed" if all(item["passed"] for item in checks) else "failed",
              "checks": checks, "passed": sum(item["passed"] for item in checks), "total": len(checks),
              "note": "Artifact integrity and engineering acceptance; not proof of a profitable strategy or unseen forward returns."}
    write_json(root / "reports" / "DELIVERY_AUDIT.json", report)
    print(json.dumps({"status": report["status"], "passed": report["passed"], "total": report["total"],
                      "failed": [item["name"] for item in checks if not item["passed"]]}, ensure_ascii=False, indent=2))
    if report["status"] != "passed":
        sys.exit(1)


if __name__ == "__main__":
    main()
