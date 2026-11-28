"""Rare-event model comparison, cost-aware thresholding and evaluation."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier,RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,average_precision_score,brier_score_loss,confusion_matrix,f1_score,precision_score,recall_score,roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from src.data import TARGET
from src.features import FEATURE_CATEGORICAL,FEATURE_NUMERIC,FEATURES,engineer_features
from src.rules import apply_rules

FALSE_NEGATIVE_COST=250.0
FALSE_POSITIVE_COST=8.0
REVIEW_COST=2.0
MAX_ALERT_RATE=.03

def build_preprocessor()->ColumnTransformer:
    numeric=Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())])
    categorical=Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore",sparse_output=False))])
    return ColumnTransformer([("numeric",numeric,FEATURE_NUMERIC),("categorical",categorical,FEATURE_CATEGORICAL)],remainder="drop")

def build_models(seed:int=42)->dict[str,Pipeline]:
    return {
      "Logistic Regression":Pipeline([("preprocess",build_preprocessor()),("model",LogisticRegression(class_weight="balanced",max_iter=2000,C=.5,random_state=seed))]),
      "Random Forest":Pipeline([("preprocess",build_preprocessor()),("model",RandomForestClassifier(n_estimators=120,max_depth=14,min_samples_leaf=8,max_features="sqrt",class_weight="balanced_subsample",n_jobs=-1,random_state=seed))]),
      "Extra Trees":Pipeline([("preprocess",build_preprocessor()),("model",ExtraTreesClassifier(n_estimators=120,max_depth=16,min_samples_leaf=6,max_features="sqrt",class_weight="balanced",n_jobs=-1,random_state=seed))]),
    }

def choose_cost_threshold(y_true,probabilities,max_alert_rate=MAX_ALERT_RATE,fn_cost=FALSE_NEGATIVE_COST,fp_cost=FALSE_POSITIVE_COST,review_cost=REVIEW_COST):
    """Minimise validation cost subject to alert-capacity constraint."""
    if not 0<max_alert_rate<=1: raise ValueError("max_alert_rate must be in (0, 1].")
    if min(fn_cost,fp_cost,review_cost)<0: raise ValueError("Cost inputs must be non-negative.")
    y=np.asarray(y_true,dtype=int); p=np.asarray(probabilities,dtype=float)
    if len(y)!=len(p) or len(y)==0: raise ValueError("Labels and probabilities must be non-empty and have equal length.")
    candidates=np.unique(np.r_[0.0,np.quantile(p,np.linspace(0,1,301)),1.0]); best=None
    for threshold in candidates:
        pred=(p>=threshold).astype(int); rate=float(pred.mean())
        if rate>max_alert_rate: continue
        tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
        cost=fn*fn_cost+fp*fp_cost+pred.sum()*review_cost
        details={"expected_cost_total":float(cost),"expected_cost_per_transaction":float(cost/len(y)),"alert_rate":rate,"precision":float(precision_score(y,pred,zero_division=0)),"recall":float(recall_score(y,pred,zero_division=0)),"false_positives":int(fp),"false_negatives":int(fn)}
        if best is None or cost<best[0]: best=(float(cost),float(threshold),details)
    if best is None: raise ValueError("No threshold satisfies the configured alert capacity.")
    return best[1],best[2]

def expected_calibration_error(y_true,probabilities,n_bins=10):
    y=np.asarray(y_true,dtype=int); p=np.asarray(probabilities,dtype=float); edges=np.linspace(0,1,n_bins+1); ece=0.0
    for i in range(n_bins):
        mask=(p>=edges[i])&(p<edges[i+1] if i<n_bins-1 else p<=1)
        if mask.any(): ece+=float(mask.mean())*abs(float(y[mask].mean())-float(p[mask].mean()))
    return float(ece)

def calculate_metrics(y_true,probabilities,threshold):
    y=np.asarray(y_true,dtype=int); p=np.asarray(probabilities,dtype=float); pred=(p>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {"pr_auc":float(average_precision_score(y,p)),"roc_auc":float(roc_auc_score(y,p)),"precision":float(precision_score(y,pred,zero_division=0)),"recall":float(recall_score(y,pred,zero_division=0)),"f1":float(f1_score(y,pred,zero_division=0)),"accuracy":float(accuracy_score(y,pred)),"specificity":float(tn/(tn+fp)) if tn+fp else 0.0,"brier_score":float(brier_score_loss(y,p)),"ece":expected_calibration_error(y,p),"threshold":float(threshold),"true_positive":int(tp),"false_positive":int(fp),"true_negative":int(tn),"false_negative":int(fn),"alert_rate":float(pred.mean())}

def _platt_calibrate(calibrator,probabilities):
    clipped=np.clip(np.asarray(probabilities,dtype=float),1e-6,1-1e-6)
    logits=np.log(clipped/(1-clipped)).reshape(-1,1)
    return calibrator.predict_proba(logits)[:,1]

def train_and_evaluate(train,validation,test,seed=42):
    """Train on past data, calibrate on early validation, select on later validation."""
    train_f=engineer_features(train); validation_f=engineer_features(validation); test_f=engineer_features(test)
    calibration_end=max(1,int(len(validation_f)*.40))
    calibration_frame=validation_f.iloc[:calibration_end]; selection_frame=validation_f.iloc[calibration_end:]
    if calibration_frame[TARGET].nunique()<2 or selection_frame[TARGET].nunique()<2: raise ValueError("Calibration and threshold-validation slices must each contain both classes.")
    X_train,y_train=train_f[FEATURES],train_f[TARGET].astype(int)
    X_cal,y_cal=calibration_frame[FEATURES],calibration_frame[TARGET].astype(int)
    X_val,y_val=selection_frame[FEATURES],selection_frame[TARGET].astype(int)
    X_test,y_test=test_f[FEATURES],test_f[TARGET].astype(int)
    rows=[]; fitted={}; test_probs={}
    for name,model in build_models(seed).items():
        model.fit(X_train,y_train); fitted[name]=model
        raw_cal=model.predict_proba(X_cal)[:,1]; raw_val=model.predict_proba(X_val)[:,1]; raw_test=model.predict_proba(X_test)[:,1]
        clipped=np.clip(raw_cal,1e-6,1-1e-6); logits=np.log(clipped/(1-clipped)).reshape(-1,1)
        calibrator=LogisticRegression(C=1.0,max_iter=1000,random_state=seed).fit(logits,y_cal)
        pv=_platt_calibrate(calibrator,raw_val); pt=_platt_calibrate(calibrator,raw_test)
        threshold,cost=choose_cost_threshold(y_val,pv)
        vm=calculate_metrics(y_val,pv,threshold); tm=calculate_metrics(y_test,pt,threshold); test_probs[name]=pt
        rows.append({"model":name,"validation_pr_auc":vm["pr_auc"],"validation_roc_auc":vm["roc_auc"],"validation_precision":vm["precision"],"validation_recall":vm["recall"],"validation_alert_rate":vm["alert_rate"],"validation_expected_cost":cost["expected_cost_total"],**{f"test_{k}":v for k,v in tm.items()}})
    comparison=pd.DataFrame(rows).sort_values("validation_pr_auc",ascending=False).reset_index(drop=True)
    selected_name=str(comparison.iloc[0]["model"]); selected_model=fitted[selected_name]
    selected_threshold=float(comparison.iloc[0]["test_threshold"]); selected_probability=test_probs[selected_name]
    test_scored=test_f.copy()
    for name,p in test_probs.items(): test_scored[name.lower().replace(" ","_")+"_probability"]=p
    test_scored["fraud_probability"]=selected_probability
    test_scored["model_flag"]=(selected_probability>=selected_threshold).astype(int)
    test_scored["decision_threshold"]=selected_threshold
    test_scored=apply_rules(test_scored)
    test_scored["review_flag"]=((test_scored["model_flag"]==1)|(test_scored["rule_flag"]==1)).astype(int)
    test_scored["review_priority"]=np.select([test_scored["fraud_probability"]>=.75,test_scored["fraud_probability"]>=.35,test_scored["review_flag"]==1],["High","Elevated","Rule review"],default="Routine")
    sample_n=min(5000,len(X_val)); sample=np.linspace(0,len(X_val)-1,sample_n,dtype=int)
    perm=permutation_importance(selected_model,X_val.iloc[sample],y_val.iloc[sample],scoring="average_precision",n_repeats=4,random_state=seed,n_jobs=-1)
    importance=pd.DataFrame({"feature":FEATURES,"importance_mean":perm.importances_mean,"importance_std":perm.importances_std}).sort_values("importance_mean",ascending=False).reset_index(drop=True)
    def triage_metrics(prediction):
        pred=np.asarray(prediction,dtype=int); tn,fp,fn,tp=confusion_matrix(y_test,pred,labels=[0,1]).ravel()
        return {"precision":float(precision_score(y_test,pred,zero_division=0)),"recall":float(recall_score(y_test,pred,zero_division=0)),"f1":float(f1_score(y_test,pred,zero_division=0)),"specificity":float(tn/(tn+fp)) if tn+fp else 0.0,"alert_rate":float(pred.mean()),"true_positive":int(tp),"false_positive":int(fp),"true_negative":int(tn),"false_negative":int(fn),"illustrative_total_cost":float(fn*FALSE_NEGATIVE_COST+fp*FALSE_POSITIVE_COST+pred.sum()*REVIEW_COST)}
    triage=pd.DataFrame([{"strategy":"Model only",**triage_metrics(test_scored["model_flag"])},{"strategy":"Rules only",**triage_metrics(test_scored["rule_flag"])},{"strategy":"Model OR rules",**triage_metrics(test_scored["review_flag"])}])
    return comparison,test_scored,importance,selected_name,selected_model,triage
