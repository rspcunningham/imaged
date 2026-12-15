"""Separate global predictive behavior from behavior inside known target regions."""
from pathlib import Path
import argparse, time, json
import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter
from score import calibrate, amplitude

HERE=Path(__file__).resolve().parent
def box(d):
    return np.s_[d['y0']-248:d['y1']-248,d['x0']-400:d['x1']-400]

t=json.loads((HERE/'mtf_template.json').read_text())
boxes={'white':box(t['normalization_rois']['white'])}
for b in t['bar_rois']:
    if b['group'] in [8,9]:
        boxes[f"g{b['group']}e{b['element']}{b['orientation']}"]=box(b['rect'])
assert len(boxes)==19
window=np.zeros((224,224),bool)
for area in boxes.values():
    assert window[area].size>0
    window[area]=True
support=~maximum_filter(window,size=25,mode='constant',cval=True)
assert support.sum()>10000 and not np.any(support&window)
def score_local(p,y):
    g,b=calibrate(p[support],y[support],True)
    residual=(amplitude(g*p+b)-amplitude(y))**2
    vals={tag:residual[q].mean() for tag,q in boxes.items()}
    for group in ['g8','g9']:
        vals[group]=np.mean([v for t,v in vals.items() if t.startswith(group)])
    return dict(gain=g,offset=b,**vals)

