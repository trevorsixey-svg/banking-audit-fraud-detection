# Banking Transaction Audit & Fraud-Risk Intelligence

A reproducible rare-event analytics workbench combining point-in-time feature engineering, cost-aware fraud-risk modelling, transparent audit rules, probability calibration, temporal validation, drift screening and human-review prioritisation.

<p align="center">
  <a href="https://github.com/trevorsixey-svg/banking-audit-fraud-detection/actions">
    <img src="https://img.shields.io/badge/CI-AUTOMATED-16877F?style=for-the-badge&logo=githubactions&logoColor=white" alt="GitHub Actions">
  </a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Tests-27%20passing-16877F" alt="Tests">
  <img src="https://img.shields.io/badge/Data-Synthetic%20only-64748B" alt="Synthetic data">
  <img src="https://img.shields.io/badge/License-MIT-64748B" alt="MIT License">
</p>

> **Responsible-use notice:** All records and labels in this repository are synthetic. A risk score or rule hit is a prioritisation signal, not proof of fraud. This demonstration must not be used to block cards, deny services, accuse customers or make other adverse decisions.

## 1. Problem statement

Payment-monitoring systems operate in a rare-event setting: the overwhelming majority of transactions are legitimate, while missed fraud and unnecessary investigations can both be costly. This project demonstrates how a financial analytics team could combine predictive ranking with explicit, reviewable audit rules while preserving a human decision point.

The analytical question is:

**Can point-in-time transaction attributes prioritise a constrained volume of transactions for human investigation, and how do model-based alerts compare with transparent rule-based triage?**

The project deliberately separates three outputs:

1. **Predictive risk:** a calibrated model score for ranking synthetic transactions.
2. **Audit evidence:** deterministic rule identifiers that explain why a transaction was flagged.
3. **Human-review priority:** a queue that combines model and rule signals without making an automated fraud determination.

## 2. Executive results

The reproducible run uses 80,000 synthetic transaction records generated with seed 42. The overall synthetic positive-label rate is 0.924%. The selected candidate is Logistic Regression, chosen by validation PR-AUC.

### Final temporal holdout performance

| Metric | Result |
|---|---:|
| PR-AUC (average precision) | **0.0718** |
| ROC-AUC | **0.7308** |
| Precision at selected threshold | **12.02%** |
| Recall at selected threshold | **22.80%** |
| F1 | **0.1574** |
| Brier score | **0.01045** |
| Expected calibration error | **0.00251** |
| Alert rate | **2.06%** |
| Selected probability threshold | **0.0430** |

The test set contains 193 positive labels. At the selected operating point, the model identifies 44, raises 322 false alerts and misses 149 positive labels. This illustrates the difficult trade-off in rare-event detection: a constrained alert queue can miss many positive cases even when ranking performance is above the base-rate benchmark. The result is intentionally reported with its limitations rather than presented as a production-ready fraud detector.

The test PR-AUC is approximately 6.6 times the test positive-label prevalence (1.09%). PR-AUC is more informative than accuracy alone for this imbalanced task.

### Candidate model comparison

| Candidate | Validation PR-AUC | Test PR-AUC | Test ROC-AUC |
|---|---:|---:|---:|
| Logistic Regression | 0.0497 | **0.0718** | **0.7308** |
| Extra Trees | 0.0342 | 0.0405 | 0.6416 |
| Random Forest | 0.0231 | 0.0369 | 0.6364 |

The selected model is determined by validation PR-AUC, not by final test performance. The test set is not used to choose the model or threshold.

## 3. Methodological design

### 3.1 Synthetic transaction data

The generator creates 80,000 transaction snapshots with timestamps, transaction amount, channel, merchant category, merchant risk score, card-present status, international indicator, approximate distance from home, device age, transaction velocity, recent failed attempts and account tenure.

The binary label is generated from an illustrative artificial risk process. The data contain no real bank, cardholder, merchant or customer information. The full raw dataset is regenerated locally and is not committed to the public repository.

### 3.2 Point-in-time feature engineering

Features are constructed only from fields defined as available at transaction authorisation time. Examples include log transaction amount, overnight indicator, one-hour velocity, cross-border card-not-present interaction, new-device indicator, unusual-distance indicator and amount relative to recent transaction volume.

Transaction identifiers, timestamps and the target are excluded from model predictors. The timestamp is used only to order the temporal partitions. The target is never used as a predictor.

### 3.3 Temporal validation and calibration

| Partition | Rows | Period |
|---|---:|---|
| Training | 44,672 | 2024-01-01 to 2024-10-31 |
| Validation | 17,543 | 2024-11-01 to 2025-02-28 |
| Test | 17,785 | 2025-03-01 to 2025-06-30 |

The validation period is further divided chronologically:

- The first 40% (7,017 observations; 1 November 2024 through 19 December 2024 at 08:50 UTC) calibrates model probabilities using Platt scaling.
- The later 60% (10,526 observations; 19 December 2024 at 08:56 UTC through 28 February 2025) selects the model and operating threshold.
- The final test period is reserved for one-time holdout evaluation.

This prevents the same validation observations from being used both to fit the calibration mapping and to select the decision threshold.

### 3.4 Models and imbalance handling

The candidate estimators are class-weighted Logistic Regression, Random Forest and Extra Trees. Each candidate uses a scikit-learn preprocessing pipeline with numeric scaling and one-hot encoding for categorical predictors. Probability calibration is fitted on the earlier calibration slice using a logistic mapping of model logits.

### 3.5 Cost-aware threshold policy

The selected threshold minimises an illustrative validation cost subject to a maximum 3% alert-capacity constraint:

\[
C = 250(FN) + 8(FP) + 2(A)
\]

where `FN` is the number of false negatives, `FP` is the number of false positives and `A` is the number of alerts requiring manual review. The cost values are hypothetical units for demonstration, not actual bank loss estimates. A real organisation must estimate its own costs, review capacity, escalation policy and customer impact.

## 4. Transparent audit rules

| Rule | Description | Illustrative trigger |
|---|---|---|
| R001 | High-value transaction | Amount at least 2,000 |
| R002 | Overnight high-value transaction | Amount at least 700 and time between 23:00 and 04:00 |
| R003 | Cross-border card-not-present | International transaction without card present |
| R004 | High one-hour velocity | At least six transactions in one hour |
| R005 | Multiple recent failed attempts | At least two failed attempts in 24 hours |
| R006 | New device and elevated merchant risk | Device age at most three days and merchant risk at least 0.65 |
| R007 | Long-distance international transaction | Distance at least 800 km and international |

Rules are deterministic and inspectable. They are not a substitute for investigation and can generate false positives. The dashboard compares model-only, rules-only and combined triage strategies.

## 5. Model monitoring and explainability

- **Permutation importance:** calculated on the later validation slice using average precision; it is a predictive diagnostic, not a causal explanation.
- **Probability calibration:** Brier score and expected calibration error are reported on the final test set.
- **Feature drift:** Population Stability Index (PSI) compares selected training and test feature distributions.
- **Subgroup screening:** precision, recall, alert rate, false-positive rate and Brier score are summarised by channel, region and merchant category.
- **Review queue:** model and rule flags are combined into a prioritised queue with transparent rule reason codes.

PSI and subgroup differences are screening signals. They do not independently establish harmful drift, fairness, legal compliance or equal treatment.

## 6. Technology stack

- Python 3.11+
- Pandas and NumPy
- scikit-learn
- Matplotlib and Seaborn
- Streamlit and Plotly
- Pytest and Ruff
- GitHub Actions

## 7. Repository architecture

```text
banking-audit-fraud-detection/
├── app.py
├── src/
│   ├── data.py          # synthetic data generation and validation
│   ├── features.py      # point-in-time feature engineering
│   ├── rules.py         # transparent audit rules and reason codes
│   ├── splitting.py     # chronological partitions
│   ├── modeling.py      # rare-event models, calibration and costs
│   ├── monitoring.py    # PSI and subgroup screening
│   ├── eda.py           # exploratory tables and charts
│   └── pipeline.py      # reproducible end-to-end execution
├── data/                # generated locally; raw data is git-ignored
├── outputs/             # committed synthetic holdout and reports
├── tests/
├── docs/
├── .github/workflows/
├── requirements.txt
└── pyproject.toml
```

## 8. Run locally

Requirements: Python 3.11 or later.

```bash
git clone https://github.com/trevorsixey-svg/banking-audit-fraud-detection.git
cd banking-audit-fraud-detection
python -m venv .venv
```

Activate the environment:

```bash
# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

Install dependencies and regenerate all outputs:

```bash
python -m pip install -r requirements-dev.txt
python -m src.pipeline --rows 80000 --seed 42
```

Launch the dashboard:

```bash
streamlit run app.py
```

Run automated checks:

```bash
python -m pytest -q
ruff check .
```

## 9. Responsible-use boundaries

- All transaction records and labels are synthetic.
- The generator is an illustrative mechanism, not a representation of real fraud patterns.
- A model probability is not proof of fraud, intent or criminal conduct.
- Do not block cards, deny services, report customers or make adverse decisions using this demonstration.
- Any real deployment requires lawful data use, privacy and security review, independent validation, calibration and drift monitoring, model governance, subgroup impact assessment, trained human review and documented escalation and appeal procedures.
- The public dashboard is a portfolio demonstration without authentication or persistent private storage. Do not upload real transaction or cardholder data.

## 10. Documentation

- [Architecture](docs/architecture.md)
- [Data dictionary](docs/data-dictionary.md)
- [Methodology](docs/methodology.md)
- [Model card](docs/model-card.md)
- [Decision policy](docs/decision-policy.md)
- [Monitoring and governance](docs/monitoring-governance.md)
- [Privacy and responsible use](docs/privacy-responsible-use.md)
- [Deployment](docs/deployment.md)
- [Generated analysis report](outputs/analysis_report.md)

## License

MIT. See [LICENSE](LICENSE).