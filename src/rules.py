"""Transparent, review-only transaction audit rules and reason codes."""
from __future__ import annotations
import pandas as pd

RULES = {
    "R001": "High-value transaction",
    "R002": "Overnight high-value transaction",
    "R003": "Cross-border card-not-present transaction",
    "R004": "High one-hour transaction velocity",
    "R005": "Multiple recent failed attempts",
    "R006": "New device with elevated merchant risk",
    "R007": "Long-distance international transaction",
}

def rule_reasons(row: pd.Series) -> list[str]:
    """Return deterministic rule IDs. A rule hit is not a fraud determination."""
    reasons: list[str] = []
    if row["amount"] >= 2000: reasons.append("R001")
    if row["amount"] >= 700 and (row["hour"] <= 4 or row["hour"] >= 23): reasons.append("R002")
    if row["is_international"] == 1 and row["card_present"] == 0: reasons.append("R003")
    if row["transactions_last_1h"] >= 6: reasons.append("R004")
    if row["failed_attempts_last_24h"] >= 2: reasons.append("R005")
    if row["device_age_days"] <= 3 and row["merchant_risk_score"] >= .65: reasons.append("R006")
    if row["distance_from_home_km"] >= 800 and row["is_international"] == 1: reasons.append("R007")
    return reasons

def apply_rules(frame: pd.DataFrame) -> pd.DataFrame:
    """Append transparent rule flags and human-readable reasons."""
    result = frame.copy()
    reasons = result.apply(rule_reasons, axis=1)
    result["rule_reason_codes"] = reasons.map(lambda values: ";".join(values))
    result["rule_flag"] = reasons.map(lambda values: int(bool(values)))
    result["rule_count"] = reasons.map(len)
    return result
