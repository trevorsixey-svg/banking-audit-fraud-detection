# Contributing

1. Open an issue describing the analytical or engineering problem.
2. Create a focused branch for the change.
3. Add or update tests for changed behaviour.
4. Run `python -m pytest -q` and `ruff check .`.
5. Regenerate outputs if data generation, modelling, thresholds or evaluation logic changes.
6. Update methodology, model card and limitations where appropriate.
7. Submit a pull request explaining assumptions, validation and known risks.

Use synthetic or appropriately licensed public data only. Never commit cardholder data, payment records, personal information, credentials or employer-owned datasets.