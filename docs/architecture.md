# Architecture

```text
Synthetic data generator
        |
        v
  Schema validation
        |
        v
Point-in-time feature engineering ----> Transparent audit rules
        |                                      |
        v                                      |
Chronological train / calibration / validation / test
        |
        v
Model comparison -> Platt calibration -> Cost-aware threshold
        |                                      |
        +------------> Human review queue <----+
        |
        v
Metrics / permutation importance / PSI / subgroup screening
        |
        v
Reproducible outputs -> Streamlit dashboard
```

The predictive model, deterministic audit rules and human-review priority are separate outputs. A flag does not establish fraud. The final holdout period is not used for model or threshold selection.
