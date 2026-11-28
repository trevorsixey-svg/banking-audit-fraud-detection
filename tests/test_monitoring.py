import pandas as pd
from src.monitoring import population_stability_index

def test_identical_distributions_have_near_zero_psi():
    x=pd.Series(range(100))
    assert abs(population_stability_index(x,x))<1e-10

def test_psi_is_non_negative():
    a=pd.Series(range(100)); b=pd.Series(range(100,200))
    assert population_stability_index(a,b)>=0
