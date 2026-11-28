import numpy as np
import pytest
from src.modeling import calculate_metrics,choose_cost_threshold

def test_threshold_respects_alert_capacity():
    y=np.array([0]*97+[1]*3); p=np.linspace(.01,.99,100)
    threshold,_=choose_cost_threshold(y,p,max_alert_rate=.03)
    assert (p>=threshold).mean()<=.03

def test_cost_threshold_rejects_invalid_capacity():
    with pytest.raises(ValueError):
        choose_cost_threshold([0,1],np.array([.1,.9]),max_alert_rate=0)

def test_metrics_include_rare_event_and_calibration_metrics():
    result=calculate_metrics(np.array([0,0,1,1]),np.array([.1,.2,.7,.9]),.5)
    assert result["pr_auc"]>0
    assert result["roc_auc"]==1
    assert "brier_score" in result and "ece" in result
