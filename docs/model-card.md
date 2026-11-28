# Model card: synthetic transaction fraud-risk demonstration

## Intended use
Demonstrate a reproducible rare-event classification and transaction-review prioritisation workflow using synthetic data.

## Out-of-scope use
- Blocking transactions or cards.
- Freezing accounts or denying services.
- Accusing customers or reporting suspected criminal conduct.
- Replacing trained investigators or institutional policy.

## Data
80,000 generated transaction records by default. No real bank, cardholder, merchant or customer data are used.

## Models
Logistic Regression, Random Forest and Extra Trees with preprocessing pipelines and Platt probability calibration.

## Selection and evaluation
Chronological training, calibration, validation and test partitions. Candidate selection uses validation PR-AUC. The final temporal test set is reserved for holdout reporting.

## Known limitations
Synthetic relationships are simplified. Threshold outcomes depend on hypothetical costs and review capacity. Drift and subgroup metrics are descriptive diagnostics. No external validity, legal compliance or fairness certification is claimed.

## Human oversight
A score or rule hit is a prioritisation signal, never proof of fraud. Any real use requires institutional governance, independent validation, privacy and security review, trained human review, escalation and appeal processes.
