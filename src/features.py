"""Point-in-time feature engineering for transaction risk modelling."""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES, validate_transactions

ENGINEERED_NUMERIC = ["log_amount", "is_night", "is_weekend", "high_velocity_1h", "high_velocity_24h", "cross_border_card_not_present", "new_device", "unusual_distance", "failed_attempts_indicator", "amount_to_recent_volume"]
FEATURE_NUMERIC = NUMERIC_FEATURES + ENGINEERED_NUMERIC + ["card_present", "is_international"]
FEATURE_CATEGORICAL = CATEGORICAL_FEATURES
FEATURES = FEATURE_NUMERIC + FEATURE_CATEGORICAL

def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create interpretable predictors from fields available at authorisation time."""
    data = validate_transactions(frame)
    result = data.copy()
    result["log_amount"] = np.log1p(result["amount"])
    result["is_night"] = ((result["hour"] <= 4) | (result["hour"] >= 23)).astype(int)
    result["is_weekend"] = (result["day_of_week"] >= 5).astype(int)
    result["high_velocity_1h"] = (result["transactions_last_1h"] >= 5).astype(int)
    result["high_velocity_24h"] = (result["transactions_last_24h"] >= 10).astype(int)
    result["cross_border_card_not_present"] = ((result["is_international"] == 1) & (result["card_present"] == 0)).astype(int)
    result["new_device"] = (result["device_age_days"] <= 7).astype(int)
    result["unusual_distance"] = (result["distance_from_home_km"] >= 600).astype(int)
    result["failed_attempts_indicator"] = (result["failed_attempts_last_24h"] >= 2).astype(int)
    result["amount_to_recent_volume"] = (result["amount"] / (result["amount_sum_last_24h"] + 1.0)).clip(0, 10)
    return result
