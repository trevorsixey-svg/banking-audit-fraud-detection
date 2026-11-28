import pytest
from src.data import generate_transactions, validate_transactions

def test_generator_is_reproducible():
    a=generate_transactions(2000,17); b=generate_transactions(2000,17)
    assert a.equals(b)

def test_generator_has_unique_ids_and_binary_target():
    frame=generate_transactions(2000,9)
    assert frame.transaction_id.is_unique
    assert set(frame.is_fraud.unique()).issubset({0,1})

def test_small_sample_is_rejected():
    with pytest.raises(ValueError,match="2,000"):
        generate_transactions(100)

def test_duplicate_id_is_rejected():
    frame=generate_transactions(2000)
    frame.loc[1,"transaction_id"]=frame.loc[0,"transaction_id"]
    with pytest.raises(ValueError,match="unique"):
        validate_transactions(frame)
