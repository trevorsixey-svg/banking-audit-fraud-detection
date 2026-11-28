# Data dictionary

One row represents one synthetic card transaction at authorisation time.

| Field | Definition |
|---|---|
| transaction_id | Synthetic unique identifier; excluded from predictors |
| transaction_time | UTC event time; used for chronological partitioning |
| amount | Transaction amount in illustrative currency units |
| hour / day_of_week | Event time features |
| merchant_category | Synthetic merchant category |
| merchant_risk_score | Synthetic merchant risk index, 0–1 |
| channel | chip_pin, contactless, ecommerce, magstripe or atm |
| card_present / is_international | Binary transaction attributes |
| region | Synthetic broad region |
| distance_from_home_km | Illustrative distance from usual location |
| device_age_days | Device identifier age |
| transactions_last_1h / 24h | Prior transaction counts |
| amount_sum_last_24h | Prior 24-hour amount total |
| failed_attempts_last_24h | Recent failed authorisation attempts |
| account_tenure_days | Account tenure |
| is_fraud | Synthetic target label; never a predictor |

Engineered features are documented in `src/features.py`.
