from src.data import generate_transactions
from src.features import FEATURES, engineer_features
from src.rules import apply_rules

def test_target_and_identifiers_are_not_features():
    assert "is_fraud" not in FEATURES
    assert "transaction_id" not in FEATURES
    assert "transaction_time" not in FEATURES

def test_engineered_features_are_created():
    frame=engineer_features(generate_transactions(2000))
    assert {"log_amount","is_night","new_device","amount_to_recent_volume"}.issubset(frame.columns)

def test_rules_add_review_reason_codes():
    frame=apply_rules(generate_transactions(2000).head(100))
    assert {"rule_flag","rule_count","rule_reason_codes"}.issubset(frame.columns)
