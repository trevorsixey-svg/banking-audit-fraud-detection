"""End-to-end reproducible transaction audit and fraud-risk pipeline."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import pandas as pd
from src.data import DATA_PATH,TARGET,generate_transactions,load_transactions
from src.eda import create_eda_outputs
from src.modeling import train_and_evaluate
from src.monitoring import drift_report,subgroup_screen
from src.splitting import temporal_split
ROOT=Path(__file__).resolve().parents[1]; OUTPUTS=ROOT/"outputs"

def run_pipeline(n_rows:int=80000,seed:int=42,use_existing:bool=False)->dict:
    DATA_PATH.parent.mkdir(parents=True,exist_ok=True); OUTPUTS.mkdir(parents=True,exist_ok=True)
    data=load_transactions(DATA_PATH) if use_existing and DATA_PATH.exists() else generate_transactions(n_rows,seed)
    if not (use_existing and DATA_PATH.exists()): data.to_csv(DATA_PATH,index=False)
    eda=create_eda_outputs(data,OUTPUTS); train,validation,test=temporal_split(data)
    comparison,scored,importance,selected,_,triage=train_and_evaluate(train,validation,test,seed)
    drift=drift_report(train,test,["amount","merchant_risk_score","distance_from_home_km","transactions_last_1h","transactions_last_24h","failed_attempts_last_24h","device_age_days"])
    subgroup=subgroup_screen(scored)
    comparison.to_csv(OUTPUTS/"model_comparison.csv",index=False); scored.to_csv(OUTPUTS/"test_scored_transactions.csv.gz",index=False,compression="gzip")
    importance.to_csv(OUTPUTS/"permutation_importance.csv",index=False); triage.to_csv(OUTPUTS/"triage_strategy_comparison.csv",index=False)
    drift.to_csv(OUTPUTS/"feature_drift.csv",index=False); subgroup.to_csv(OUTPUTS/"subgroup_screening.csv",index=False)
    split={name:{"rows":int(len(part)),"start":str(part.transaction_time.min()),"end":str(part.transaction_time.max()),"fraud_rate":float(part[TARGET].mean())} for name,part in [("training",train),("validation",validation),("test",test)]}
    (OUTPUTS/"temporal_split.json").write_text(json.dumps(split,indent=2),encoding="utf-8")
    row=comparison.loc[comparison.model==selected].iloc[0]
    summary={"project":"Banking Transaction Audit and Fraud-Risk Intelligence","dataset_type":"synthetic only","seed":seed,"transactions":int(len(data)),"synthetic_positive_rate":float(data[TARGET].mean()),"selected_model_by_validation_pr_auc":selected,"temporal_splits":split,"selected_model_test_metrics":{k:(float(v) if hasattr(v,"item") else v) for k,v in row.items() if k.startswith("test_")},"threshold_policy":"Minimise validation expected cost subject to a 3% alert-capacity ceiling.","cost_assumptions":{"false_negative":250,"false_positive":8,"manual_review":2},"warning":"Synthetic data only. A model score or rule hit is not proof of fraud and must not trigger adverse action."}
    (OUTPUTS/"run_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    report=f"""# Transaction audit and fraud-risk analysis report\n\nThis reproducible demonstration uses **{len(data):,} synthetic transaction records** with a generated positive-label rate of **{data[TARGET].mean():.2%}**. The selected model is **{selected}**.\n\n## Model comparison\n\n{comparison.to_markdown(index=False,floatfmt='.3f')}\n\n## Triage comparison\n\n{triage.to_markdown(index=False,floatfmt='.3f')}\n\n## Drift screening\n\n{drift.to_markdown(index=False,floatfmt='.3f')}\n\n## Subgroup screening\n\n{subgroup.to_markdown(index=False,floatfmt='.3f')}\n\nAll data and labels are synthetic. Scores and rules are investigation-prioritisation signals, not proof of fraud. No real-world external validation has been performed.\n"""
    (OUTPUTS/"analysis_report.md").write_text(report,encoding="utf-8")
    return summary

def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--rows",type=int,default=80000); parser.add_argument("--seed",type=int,default=42); parser.add_argument("--use-existing",action="store_true"); args=parser.parse_args()
    print(json.dumps(run_pipeline(args.rows,args.seed,args.use_existing),indent=2))

if __name__=="__main__": main()
