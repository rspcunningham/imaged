"""Held-out layout with no rings. Align to the closest nominal slots using coordinates alone."""
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
D=Path(__file__).resolve().parent
target=np.load(D.parent/'imaged-synthetic/kxy.npy')[:,:97].T
all_k=[]
for index in range(8):
    g=np.random.default_rng(923900+index)
    t=np.arange(97,dtype=float)
    theta=t*np.pi*(3-np.sqrt(5))+g.uniform(-np.pi,np.pi)
    radius=np.sqrt(t/96)*g.uniform(.225,.27)
    k=np.stack((radius*np.cos(theta),radius*np.sin(theta)),1)
    rows,cols=linear_sum_assignment(((target[1:,None,:]-k[None,1:,:])**2).sum(-1))
    assert np.array_equal(rows,np.arange(96))
    all_k.append(k[np.r_[0,1+cols]])
np.save(D/'spirals.npy',np.array(all_k,dtype='f'))
