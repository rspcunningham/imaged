"""Construct a smooth initial amplitude from the same measured central LED."""
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter
P=Path(__file__).resolve().parent
a=abs(np.load(P.parent/'fits/A/0000.npz')['object'])
ref=np.sqrt(np.mean(a[534:556,80:495].astype(float)**2))
# Suppress central-image overshoot before smoothing, only on the initial field.
s=gaussian_filter(np.minimum(a.astype(float),ref),sigma=5.0,mode='reflect').astype(np.float32)
np.save(P/'smooth.npy',s)
print('White cap',ref,'smoothed range',s.min(),s.max())
