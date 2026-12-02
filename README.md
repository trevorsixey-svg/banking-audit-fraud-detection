# Banking Transaction Audit & Fraud-Risk Intelligence


> **Access note:** Anonymous requests currently redirect to Streamlit Community Cloud sign-in. To make this application publicly viewable, change its Sharing setting to **This app is public and searchable** in Streamlit Community Cloud.

A reproducible rare-event analytics workbench combining point-in-time feature engineering, cost-aware fraud-risk modelling, transparent audit rules, probability calibration, temporal validation, drift screening and human-review prioritisation.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Data-Synthetic%20only-64748B" alt="Synthetic data">
  <img src="https://img.shields.io/badge/License-MIT-64748B" alt="MIT license">
</p>

> **Responsible-use notice:** All records and labels are synthetic. A risk score or rule hit is a prioritisation signal, not proof of fraud. This demonstration must not be used to block cards, deny services, accuse customers or make other adverse decisions.

## Streamlit app URL (sign-in currently required)

<a href="https://banking-audit-fraud-detection-yfjy5mnsfpokxapqcthmdc.streamlit.app">Open the Banking Transaction Audit & Fraud-Risk Intelligence app URL (sign-in required)</a>

The public app generates and analyses synthetic transaction records. It is a portfolio demonstration only; do not upload real cardholder, account or confidential banking data.

## Research and engineering question

Can point-in-time transaction attributes prioritise a constrained volume of transactions for human investigation, and how do model-based alerts compare with transparent rule-based triage?

The project deliberately separates:
1. **Predictive risk:** a calibrated model score for ranking synthetic transactions.
2. **Audit evidence:** deterministic rule identifiers that explain why a transaction was flagged.
3. **Human-review priority:** a queue that combines model and rule signals without making an automated fraud determination.

## Demonstration results

The reproducible run uses 80,000 synthetic transaction records generated with seed 42. The overall synthetic positive-label rate is 0.924%. Logistic Regression was selected using validation PR-AUC.

| Metric | Temporal test result |
|---|---:|
| PR-AUC (average precision) | 0.0718 |
| ROC-AUC | 0.7308 |
| Precision at selected threshold | 12.02% |
| Recall at selected threshold | 22.80% |
| F1 | 0.1574 |
| Brier score | 0.01045 |
| Expected calibration error | 0.00251 |
| Alert rate | 2.06% |

The test set contains 193 positive labels. At the selected operating point, the model identifies 44, raises 322 false alerts and misses 149 positive labels. This illustrates the difficult trade-off in rare-event detection. These results are specific to an artificial generator and are not real-world estimates.

## Technical scope

- Strict schema validation and deterministic synthetic data generation.
- Point-in-time feature engineering with leakage exclusions.
- Chronological training, calibration, validation and final holdout test.
- Logistic Regression, Random Forest and Extra Trees.
- Platt probability calibration.
- Cost-aware threshold selection with a 3% alert-capacity ceiling.
- Seven transparent audit rules with reason codes.
- Human-review queue and triage strategy comparison.
- Transaction-level investigation workspace with channel, merchant, priority, probability, amount and transaction-ID filters.
- Selected transaction evidence cards with point-in-time context, model probability, deterministic rule descriptions and downloadable JSON review packets.
- Permutation importance and model diagnostics.
- Population Stability Index (PSI) drift screening.
- Subgroup performance screening.
- Streamlit dashboard, Pytest and GitHub Actions.

## Temporal validation design

| Partition | Rows | Period |
|---|---:|---|
| Training | 44,672 | 2024-01-01 to 2024-10-31 |
| Calibration | 7,017 | 2024-11-01 to 2024-12-19 |
| Validation | 10,526 | 2024-12-19 to 2025-02-28 |
| Test | 17,785 | 2025-03-01 to 2025-06-30 |

Calibration and threshold selection use separate chronological slices. The final test period is reserved for holdout evaluation.

## Technology stack

Python 3.11+, Pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Streamlit, Plotly, Pytest, Ruff and GitHub Actions.

## Run locally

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

Install dependencies, run tests and generate all outputs:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
ruff check .
python -m src.pipeline --rows 80000 --seed 42
streamlit run app.py
```

## Repository structure

```text
banking-audit-fraud-detection/
├── app.py
├── src/
│   ├── data.py
│   ├── features.py
│   ├── rules.py
│   ├── splitting.py
│   ├── modeling.py
│   ├── monitoring.py
│   ├── eda.py
│   └── pipeline.py
├── tests/
├── docs/
├── outputs/                 # reproducible demonstration artefacts
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
└── .github/workflows/
```

## Documentation

- [Architecture](docs/architecture.md)
- [Methodology](docs/methodology.md)
- [Data dictionary](docs/data-dictionary.md)
- [Model card](docs/model-card.md)
- [Decision policy](docs/decision-policy.md)
- [Monitoring and governance](docs/monitoring-governance.md)
- [Privacy and responsible use](docs/privacy-responsible-use.md)
- [Deployment guide](docs/deployment.md)
- [Generated analysis report](outputs/analysis_report.md)

## Limitations and responsible use

The synthetic feature relationships and labels are simplified and do not represent actual criminal behaviour or banking fraud typologies. Threshold results depend on hypothetical costs and assumed review capacity. Subgroup summaries are descriptive and do not constitute fairness certification. Permutation importance is not causal explanation. No real-world external validation, intervention impact, legal review or production security assessment has been completed.

Any real application requires lawful data use, privacy and security review, independent validation, calibration, drift monitoring, subgroup impact assessment, model governance, trained human review and documented escalation and appeal procedures.

## License

MIT. See [LICENSE](LICENSE).
