import pandas as pd
from bicam.config import CHEXPERT_LABELS
from bicam.data import encode_labels

def test_uncertain_and_missing():
    row=pd.Series(dict(zip(CHEXPERT_LABELS,[1,0,-1,float('nan')]+[0]*10)))
    y,m=encode_labels(row)
    assert list(y[:4])==[1,0,0,0]
    assert list(m[:4])==[1,1,0,0]

