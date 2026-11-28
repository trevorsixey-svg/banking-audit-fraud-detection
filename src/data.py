"""Deterministic synthetic transaction generation and strict schema validation."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
DATA_PATH=ROOT/"data"/"transactions_synthetic.csv"
TARGET="is_fraud"
TIME_COLUMN="transaction_time"
ID_COLUMN="transaction_id"
NUMERIC_FEATURES=["amount","hour","day_of_week","distance_from_home_km","transactions_last_1h","transactions_last_24h","amount_sum_last_24h","failed_attempts_last_24h","merchant_risk_score","device_age_days","account_tenure_days"]
CATEGORICAL_FEATURES=["merchant_category","channel","region"]
BASE_FEATURES=NUMERIC_FEATURES+CATEGORICAL_FEATURES+["card_present","is_international"]
REQUIRED_COLUMNS=[ID_COLUMN,TIME_COLUMN,*BASE_FEATURES,TARGET]

def generate_transactions(n_rows:int=80_000,seed:int=42)->pd.DataFrame:
    """Generate synthetic point-in-time card transactions with rare fraud labels."""
    if n_rows<2_000: raise ValueError("n_rows must be at least 2,000 for temporal fraud evaluation.")
    rng=np.random.default_rng(seed)
    start=pd.Timestamp("2024-01-01",tz="UTC"); end=pd.Timestamp("2025-06-30 23:59:59",tz="UTC")
    seconds=int((end-start).total_seconds())
    transaction_time=pd.to_datetime(start+pd.to_timedelta(rng.integers(0,seconds,size=n_rows),unit="s"),utc=True)
    amount=np.clip(rng.lognormal(3.65,1.05,n_rows),1,12000).round(2)
    hour=transaction_time.hour.to_numpy(); day=transaction_time.dayofweek.to_numpy()
    merchant_category=rng.choice(["grocery","fuel","electronics","travel","digital_goods","restaurant","cash_withdrawal","general_retail"],n_rows,p=[.18,.10,.09,.07,.11,.16,.05,.24])
    merchant_risk=rng.beta(2,7,n_rows)
    channel=rng.choice(["chip_pin","contactless","ecommerce","magstripe","atm"],n_rows,p=[.38,.27,.23,.04,.08])
    card_present=np.isin(channel,["chip_pin","contactless","magstripe"]).astype(int)
    international=rng.binomial(1,.105,n_rows)
    region=rng.choice(["Northeast","Midwest","South","West"],n_rows,p=[.20,.22,.34,.24])
    distance=np.clip(rng.gamma(1.6,75,n_rows),0,2500).round(2)
    device_age=np.clip(rng.lognormal(3.4,1,n_rows),0,2000).astype(int)
    tx_1h=np.clip(rng.poisson(1.1,n_rows),0,20)
    tx_24h=np.clip(tx_1h+rng.poisson(2.8,n_rows),0,35)
    amount_24h=(amount+rng.gamma(2,55,n_rows)*tx_24h).round(2)
    failed=np.clip(rng.poisson(.12,n_rows),0,8)
    tenure=np.clip(rng.gamma(3,260,n_rows),1,5000).astype(int)
    night=((hour<=4)|(hour>=23)).astype(int); high_amount=(amount>=1200).astype(int)
    high_velocity=(tx_1h>=5).astype(int); cross=((international==1)&(card_present==0)).astype(int)
    new_device=(device_age<=7).astype(int); unusual=(distance>=600).astype(int)
    digital=np.isin(channel,["ecommerce","magstripe"]).astype(int)
    risky=np.isin(merchant_category,["digital_goods","cash_withdrawal"]).astype(int)
    log_odds=(-6.15+1.05*night+1.05*high_amount+1.25*high_velocity+1.45*cross+.95*new_device+.95*unusual+1.05*(failed>=2)+1.25*merchant_risk+.75*digital+.55*risky+.35*(tenure<45)+.25*(day>=5)+.35*international)
    late=(transaction_time>=pd.Timestamp("2025-01-01",tz="UTC")).astype(float)
    log_odds=log_odds+.18*late*(high_velocity+cross)
    probability=1/(1+np.exp(-log_odds)); label=rng.binomial(1,probability).astype(int)
    frame=pd.DataFrame({ID_COLUMN:[f"TXN-{i:08d}" for i in range(1,n_rows+1)],TIME_COLUMN:transaction_time,"amount":amount,"hour":hour,"day_of_week":day,"merchant_category":merchant_category,"merchant_risk_score":merchant_risk.round(5),"channel":channel,"card_present":card_present,"is_international":international,"region":region,"distance_from_home_km":distance,"device_age_days":device_age,"transactions_last_1h":tx_1h,"transactions_last_24h":tx_24h,"amount_sum_last_24h":amount_24h,"failed_attempts_last_24h":failed,"account_tenure_days":tenure,TARGET:label})
    return validate_transactions(frame)

def validate_transactions(frame:pd.DataFrame)->pd.DataFrame:
    """Validate schema, identifier uniqueness, time and key numeric constraints."""
    if not isinstance(frame,pd.DataFrame) or frame.empty: raise ValueError("Transactions must be a non-empty DataFrame.")
    missing=sorted(set(REQUIRED_COLUMNS)-set(frame.columns))
    if missing: raise ValueError("Missing required columns: "+", ".join(missing))
    data=frame[REQUIRED_COLUMNS].copy()
    data[TIME_COLUMN]=pd.to_datetime(data[TIME_COLUMN],utc=True,errors="coerce")
    if data[TIME_COLUMN].isna().any(): raise ValueError("transaction_time contains invalid or missing timestamps.")
    if data[ID_COLUMN].isna().any() or data[ID_COLUMN].duplicated().any(): raise ValueError("transaction_id must be present and unique.")
    for column in NUMERIC_FEATURES+["card_present","is_international",TARGET]:
        data[column]=pd.to_numeric(data[column],errors="coerce")
        if data[column].isna().any() or not np.isfinite(data[column]).all(): raise ValueError(f"{column} contains missing or non-finite values.")
    if not data[TARGET].isin([0,1]).all(): raise ValueError("is_fraud must contain only 0 and 1.")
    if (data["amount"]<=0).any(): raise ValueError("amount must be greater than zero.")
    if not data["merchant_risk_score"].between(0,1).all(): raise ValueError("merchant_risk_score must be between 0 and 1.")
    if not data["card_present"].isin([0,1]).all() or not data["is_international"].isin([0,1]).all(): raise ValueError("card_present and is_international must be binary.")
    for column in CATEGORICAL_FEATURES:
        if data[column].isna().any(): raise ValueError(f"{column} contains missing values.")
        data[column]=data[column].astype(str)
    return data.sort_values(TIME_COLUMN).reset_index(drop=True)

def load_transactions(path:str|Path)->pd.DataFrame:
    """Load and validate a CSV transaction dataset."""
    return validate_transactions(pd.read_csv(path,parse_dates=[TIME_COLUMN]))
