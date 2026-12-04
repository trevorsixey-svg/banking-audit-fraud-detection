from src.data import generate_transactions
from src.eda import create_eda_outputs


def test_eda_writes_transaction_summaries_and_charts(tmp_path):
    frame = generate_transactions(2000, seed=41)

    outputs = create_eda_outputs(frame, tmp_path)

    assert {
        "data_quality",
        "fraud_by_channel",
        "fraud_by_merchant",
        "monthly_fraud_trend",
        "amount_by_label",
    } == set(outputs)
    assert outputs["data_quality"]["missing_count"].sum() == 0
    expected = [
        "data_quality.csv",
        "fraud_by_channel.csv",
        "fraud_by_merchant.csv",
        "monthly_fraud_trend.csv",
        "amount_by_label.csv",
        "fraud_by_channel.png",
        "monthly_fraud_trend.png",
        "amount_by_label.png",
    ]
    assert all((tmp_path / name).is_file() for name in expected)
