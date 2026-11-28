from src.data import generate_transactions
from src.splitting import temporal_split

def test_temporal_partitions_are_ordered():
    train,val,test=temporal_split(generate_transactions(5000))
    assert train.transaction_time.max()<val.transaction_time.min()
    assert val.transaction_time.max()<test.transaction_time.min()
    assert len(train)+len(val)+len(test)==5000
