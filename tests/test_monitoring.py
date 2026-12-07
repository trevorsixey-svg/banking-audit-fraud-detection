import numpy as np
import pandas as pd
import pytest

from src.monitoring import drift_report, population_stability_index, subgroup_screen


def test_identical_distributions_have_near_zero_psi():
    x = pd.Series(range(100))
    assert abs(population_stability_index(x, x)) < 1e-10


def test_psi_is_non_negative():
    a = pd.Series(range(100))
    b = pd.Series(range(100, 200))
    assert population_stability_index(a, b) >= 0


def test_psi_handles_empty_and_constant_reference_series():
    assert np.isnan(population_stability_index(pd.Series([np.nan]), pd.Series([1, 2])))
    assert population_stability_index(pd.Series([4] * 10), pd.Series([1, 2, 3])) == 0.0


def test_drift_report_labels_missing_and_high_drift():
    train = pd.DataFrame({"amount": range(100), "empty": [np.nan] * 100})
    current = pd.DataFrame({"amount": range(100, 200), "empty": [np.nan] * 100})
    report = drift_report(train, current, ["amount", "empty"])
    assert set(report["feature"]) == {"amount", "empty"}
    assert "High" in set(report["screening_level"])
    assert "Not available" in set(report["screening_level"])


def test_subgroup_screen_reports_metrics_and_small_sample_flags():
    frame = pd.DataFrame({
        "channel": ["web", "web", "store", "store"],
        "region": ["north", "south", "north", "south"],
        "merchant_category": ["grocery", "fuel", "grocery", "fuel"],
        "is_fraud": [0, 1, 0, 1],
        "model_flag": [0, 1, 1, 1],
        "fraud_probability": [0.1, 0.8, 0.4, 0.9],
    })
    result = subgroup_screen(frame, minimum_n=3)
    assert len(result) == 12
    assert result["small_sample_warning"].all()
    assert {"precision", "recall", "false_positive_rate", "brier_score"}.issubset(result.columns)
