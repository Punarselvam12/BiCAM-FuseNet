import numpy as np
from bicam.metrics import compute_metrics
from bicam.config import CHEXPERT_LABELS

def test_perfect_valid_predictions():
    y=np.tile([[0],[1],[0]],(1,14)); p=y.astype(float); m=np.ones_like(y); m[2]=0; p[2]=1
    r=compute_metrics(p,y,m)
    assert r['accuracy']==r['auc_macro']==r['f1_macro']==1.0

