"""Exploratory summaries and plots for synthetic transaction monitoring."""
from __future__ import annotations
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from src.data import TARGET
sns.set_theme(style="whitegrid",context="notebook")

def create_eda_outputs(frame:pd.DataFrame,output_dir:str|Path)->dict[str,pd.DataFrame]:
    output=Path(output_dir); output.mkdir(parents=True,exist_ok=True); data=frame.copy()
    data["transaction_month"]=data["transaction_time"].dt.tz_convert(None).dt.to_period("M").astype(str)
    quality=data.isna().sum().rename("missing_count").to_frame(); quality["missing_pct"]=quality["missing_count"]/len(data)*100
    channel=data.groupby("channel",observed=True)[TARGET].agg(transactions="count",fraud_rate="mean").reset_index()
    merchant=data.groupby("merchant_category",observed=True)[TARGET].agg(transactions="count",fraud_rate="mean").reset_index()
    monthly=data.groupby("transaction_month",observed=True)[TARGET].agg(transactions="count",fraud_rate="mean").reset_index()
    amount=data.groupby(TARGET)["amount"].describe().reset_index()
    quality.to_csv(output/"data_quality.csv"); channel.to_csv(output/"fraud_by_channel.csv",index=False); merchant.to_csv(output/"fraud_by_merchant.csv",index=False); monthly.to_csv(output/"monthly_fraud_trend.csv",index=False); amount.to_csv(output/"amount_by_label.csv",index=False)
    fig,ax=plt.subplots(figsize=(8,4.8)); sns.barplot(data=channel,x="channel",y="fraud_rate",color="#315b91",ax=ax); ax.set(title="Synthetic fraud-label rate by channel",xlabel="Transaction channel",ylabel="Positive-label rate"); ax.tick_params(axis="x",rotation=20); fig.tight_layout(); fig.savefig(output/"fraud_by_channel.png",dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4.8)); ax.plot(monthly["transaction_month"],monthly["fraud_rate"],marker="o",color="#16877f"); ax.set(title="Monthly synthetic positive-label rate",xlabel="Transaction month",ylabel="Positive-label rate"); ax.tick_params(axis="x",rotation=55); fig.tight_layout(); fig.savefig(output/"monthly_fraud_trend.png",dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.8)); sns.boxplot(data=data,x=TARGET,y="amount",showfliers=False,color="#d9e5f2",ax=ax); ax.set(title="Transaction amount by synthetic label",xlabel="Synthetic fraud label",ylabel="Amount"); fig.tight_layout(); fig.savefig(output/"amount_by_label.png",dpi=180); plt.close(fig)
    return {"data_quality":quality,"fraud_by_channel":channel,"fraud_by_merchant":merchant,"monthly_fraud_trend":monthly,"amount_by_label":amount}
