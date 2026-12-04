import json

import pandas as pd

import src.pipeline as pipeline_module


def test_pipeline_orchestrates_audit_stages_and_writes_outputs(tmp_path, monkeypatch):
    frame = pd.DataFrame(
        {
            "transaction_id": [f"TX-{i:03d}" for i in range(12)],
            "transaction_time": pd.date_range("2025-01-01", periods=12, freq="D", tz="UTC"),
            "is_fraud": [0, 1] * 6,
        }
    )
    train, validation, test = frame.iloc[:6], frame.iloc[6:9], frame.iloc[9:]
    comparison = pd.DataFrame(
        [
            {
                "model": "Logistic Regression",
                "test_pr_auc": 0.61,
                "test_roc_auc": 0.72,
                "test_precision": 0.50,
                "test_recall": 0.75,
                "test_brier_score": 0.18,
            }
        ]
    )
    scored = test.copy()
    scored["fraud_probability"] = [0.1, 0.8, 0.2]
    importance = pd.DataFrame([{"feature": "amount", "importance_mean": 0.08}])
    triage = pd.DataFrame([{"strategy": "capacity_limited", "expected_cost": 100.0}])
    drift = pd.DataFrame([{"feature": "amount", "population_stability_index": 0.05}])
    subgroup = pd.DataFrame([{"dimension": "region", "group": "West", "n_transactions": 3}])

    monkeypatch.setattr(pipeline_module, "DATA_PATH", tmp_path / "data" / "sample.csv")
    monkeypatch.setattr(pipeline_module, "OUTPUTS", tmp_path / "outputs")
    monkeypatch.setattr(pipeline_module, "generate_transactions", lambda *_: frame.copy())
    monkeypatch.setattr(pipeline_module, "create_eda_outputs", lambda *_: {})
    monkeypatch.setattr(pipeline_module, "temporal_split", lambda _: (train, validation, test))
    monkeypatch.setattr(
        pipeline_module,
        "train_and_evaluate",
        lambda *_args, **_kwargs: (
            comparison,
            scored,
            importance,
            "Logistic Regression",
            object(),
            triage,
        ),
    )
    monkeypatch.setattr(pipeline_module, "drift_report", lambda *_: drift)
    monkeypatch.setattr(pipeline_module, "subgroup_screen", lambda *_: subgroup)

    result = pipeline_module.run_pipeline(n_rows=12, seed=9)

    assert result["transactions"] == 12
    assert result["selected_model_by_validation_pr_auc"] == "Logistic Regression"
    assert (tmp_path / "data" / "sample.csv").is_file()
    assert (tmp_path / "outputs" / "analysis_report.md").is_file()
    assert (tmp_path / "outputs" / "test_scored_transactions.csv.gz").is_file()
    summary = json.loads((tmp_path / "outputs" / "run_summary.json").read_text())
    assert summary["seed"] == 9
    assert summary["dataset_type"] == "synthetic only"
