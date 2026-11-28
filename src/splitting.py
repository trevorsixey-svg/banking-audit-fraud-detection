"""Chronological partitions for transaction fraud evaluation."""
from __future__ import annotations
import pandas as pd
from src.data import TARGET, TIME_COLUMN, validate_transactions

def temporal_split(frame: pd.DataFrame, train_end: str = "2024-10-31 23:59:59+00:00", validation_end: str = "2025-02-28 23:59:59+00:00") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split in time order; no future observations enter earlier partitions."""
    data = validate_transactions(frame)
    train_cutoff, validation_cutoff = pd.Timestamp(train_end), pd.Timestamp(validation_end)
    if train_cutoff >= validation_cutoff:
        raise ValueError("train_end must precede validation_end.")
    train = data[data[TIME_COLUMN] <= train_cutoff].copy()
    validation = data[(data[TIME_COLUMN] > train_cutoff) & (data[TIME_COLUMN] <= validation_cutoff)].copy()
    test = data[data[TIME_COLUMN] > validation_cutoff].copy()
    for name, part in [("training", train), ("validation", validation), ("test", test)]:
        if part.empty: raise ValueError(f"{name} partition is empty.")
        if part[TARGET].nunique() < 2: raise ValueError(f"{name} partition must contain both target classes.")
    if not train[TIME_COLUMN].max() < validation[TIME_COLUMN].min(): raise ValueError("Training and validation partitions overlap in time.")
    if not validation[TIME_COLUMN].max() < test[TIME_COLUMN].min(): raise ValueError("Validation and test partitions overlap in time.")
    return train, validation, test
