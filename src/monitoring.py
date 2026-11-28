"""Population stability and subgroup screening diagnostics."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, confusion_matrix, precision_score, recall_score

def population_stability_index(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Calculate PSI using reference quantile bins with small-count smoothing."""
    ref = pd.to_numeric(reference, errors="coerce").dropna().to_numpy()
    cur = pd.to_numeric(current, errors="coerce").dropna().to_numpy()
    if len(ref) == 0 or len(cur) == 0: return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3: return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    ref_pct = (ref_counts + .5) / (ref_counts.sum() + .5 * len(ref_counts))
    cur_pct = (cur_counts + .5) / (cur_counts.sum() + .5 * len(cur_counts))
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))

def drift_report(train: pd.DataFrame, test: pd.DataFrame, numeric_columns: list[str]) -> pd.DataFrame:
    rows = []
    for column in numeric_columns:
        psi = population_stability_index(train[column], test[column])
        level = "Not available" if np.isnan(psi) else "Low" if psi < .10 else "Moderate" if psi < .25 else "High"
        rows.append({"feature": column, "training_mean": float(train[column].mean()), "test_mean": float(test[column].mean()), "population_stability_index": psi, "screening_level": level})
    return pd.DataFrame(rows).sort_values("population_stability_index", ascending=False)

def subgroup_screen(test_scored: pd.DataFrame, groups: tuple[str, ...] = ("channel", "region", "merchant_category"), minimum_n: int = 50) -> pd.DataFrame:
    rows = []
    for dimension in groups:
        for value, part in test_scored.groupby(dimension, dropna=False):
            y, pred = part["is_fraud"].to_numpy(dtype=int), part["model_flag"].to_numpy(dtype=int)
            tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
            rows.append({"dimension": dimension, "group": str(value), "n_transactions": int(len(part)), "observed_fraud_rate": float(y.mean()), "alert_rate": float(pred.mean()), "precision": float(precision_score(y, pred, zero_division=0)), "recall": float(recall_score(y, pred, zero_division=0)), "false_positive_rate": float(fp / (fp + tn)) if tn + fp else np.nan, "brier_score": float(brier_score_loss(y, part["fraud_probability"])), "small_sample_warning": bool(len(part) < minimum_n)})
    return pd.DataFrame(rows)
