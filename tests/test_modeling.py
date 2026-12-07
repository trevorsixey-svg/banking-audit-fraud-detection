import numpy as np
import pytest

from src.data import generate_transactions
from src.modeling import (
    _platt_calibrate,
    build_models,
    build_preprocessor,
    calculate_metrics,
    choose_cost_threshold,
    expected_calibration_error,
    train_and_evaluate,
)
from src.splitting import temporal_split


def test_threshold_respects_alert_capacity():
    y = np.array([0] * 97 + [1] * 3)
    p = np.linspace(0.01, 0.99, 100)
    threshold, details = choose_cost_threshold(y, p, max_alert_rate=0.03)
    assert (p >= threshold).mean() <= 0.03
    assert details["expected_cost_total"] >= 0


def test_cost_threshold_rejects_invalid_capacity():
    with pytest.raises(ValueError):
        choose_cost_threshold([0, 1], np.array([0.1, 0.9]), max_alert_rate=0)


def test_cost_threshold_rejects_invalid_lengths_and_costs():
    with pytest.raises(ValueError, match="equal length"):
        choose_cost_threshold([0, 1], np.array([0.2]))
    with pytest.raises(ValueError, match="non-negative"):
        choose_cost_threshold([0, 1], np.array([0.2, 0.8]), fn_cost=-1)
    with pytest.raises(ValueError, match="No threshold"):
        choose_cost_threshold([0, 1], np.array([1.0, 1.0]), max_alert_rate=0.03)


def test_metrics_include_rare_event_and_calibration_metrics():
    result = calculate_metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.7, 0.9]), 0.5)
    assert result["pr_auc"] > 0
    assert result["roc_auc"] == 1
    assert "brier_score" in result and "ece" in result


def test_calibration_error_is_zero_for_perfectly_calibrated_bins():
    assert expected_calibration_error([0, 1], np.array([0.0, 1.0]), n_bins=2) == 0.0


def test_preprocessor_and_model_factory_build_expected_pipelines():
    preprocessor = build_preprocessor()
    models = build_models(seed=7)
    assert len(preprocessor.transformers) == 2
    assert set(models) == {"Logistic Regression", "Random Forest", "Extra Trees"}
    assert all(list(model.named_steps) == ["preprocess", "model"] for model in models.values())


def test_platt_calibration_returns_bounded_probabilities():
    from sklearn.linear_model import LogisticRegression

    logits = np.array([-2.0, -1.0, 1.0, 2.0]).reshape(-1, 1)
    labels = np.array([0, 0, 1, 1])
    calibrator = LogisticRegression().fit(logits, labels)
    calibrated = _platt_calibrate(calibrator, np.array([0.01, 0.5, 0.99]))
    assert calibrated.shape == (3,)
    assert np.all((calibrated >= 0) & (calibrated <= 1))



def test_end_to_end_fraud_model_calibration_scoring_and_triage():
    transactions = generate_transactions(n_rows=5000, seed=101)
    train, validation, test = temporal_split(transactions)
    comparison, scored, importance, selected, model, triage = train_and_evaluate(
        train, validation, test, seed=101
    )

    assert len(comparison) == 3
    assert comparison["validation_pr_auc"].is_monotonic_decreasing
    assert selected == comparison.iloc[0]["model"]
    assert model is not None
    assert len(scored) == len(test)
    assert scored["fraud_probability"].between(0, 1).all()
    assert set(scored["review_flag"].unique()).issubset({0, 1})
    assert {"rule_reason_codes", "rule_flag", "review_priority"}.issubset(scored.columns)
    assert set(triage["strategy"]) == {"Model only", "Rules only", "Model OR rules"}
    assert set(importance["feature"]).issubset(set(scored.columns))
