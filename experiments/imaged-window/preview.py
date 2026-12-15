"""Interim full-resolution comparisons before the last model finishes."""
import figures as f
import numpy as np
from settings import *
from sampling import crop,white
from pathlib import Path
import matplotlib.pyplot as plt
def save(fig,key,large=0):
    fig.savefig(P/f'Preview-{key}.png',dpi=96,facecolor='white')
    plt.close(fig)
def get(k,case):
    if k=='wide' and case=='july':
        a=np.load(D/k/f'{case}.npy').astype(float)**2
        return a/crop(a,white).mean()
    return old(k,case)
old=f.get
f.get=get
f.MODELS=['base','wide','slide','pixel','cnn']
f.save=save
f.charts('july');f.charts('syn');f.details()
f.MODELS=['base','wide','slide','pixel']
f.shifted()
