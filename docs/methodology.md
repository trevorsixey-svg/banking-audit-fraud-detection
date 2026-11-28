# Methodology

## Unit and target
One row represents a synthetic card transaction at authorisation time. `is_fraud` is an artificial binary outcome used solely for this demonstration.

## Feature engineering
Predictors are defined as available at authorisation time. Identifiers and timestamps are excluded from the feature matrix; the timestamp is used for temporal splitting. The target is never used as a predictor.

## Temporal design
The pipeline separates training, early calibration, later validation and final test periods chronologically. Platt scaling is fitted on the calibration slice. Model selection and cost-aware threshold selection use the later validation slice. The final test period is held out.

## Candidate models
Logistic Regression, Random Forest and Extra Trees are compared using a shared preprocessing pipeline. The selected model is determined by validation PR-AUC.

## Operating threshold
The threshold minimises a transparent illustrative cost function subject to a 3% alert-capacity ceiling. Costs are hypothetical, not banking loss estimates.

## Evaluation
Metrics include PR-AUC, ROC-AUC, precision, recall, F1, specificity, Brier score, expected calibration error and alert rate. PR-AUC is emphasised because the positive class is rare.

## Explainability and monitoring
Permutation importance is a model-specific predictive diagnostic. PSI is used as a distribution-shift screening statistic. Subgroup metrics are descriptive and do not constitute fairness certification.

## Limitations
All results depend on a synthetic data-generating process. No real-world external validation or production deployment assessment is claimed.
