from probe import *
for step in [1000,200]:
 p=[np.load(v) for v in sorted((R/'cache').glob(f'*_{step}_bands.npz'))]
 if not p:continue
 H=np.stack([v['gram'] for v in p])
 print('step',step,'folds',len(p))
 n=H.shape[-1]-2;idx=p[0]['ring']<3
 g=H[...,:n,:n]
 a=H[...,:n,n:]
 q=a@np.linalg.solve(H[...,n:,n:],np.swapaxes(a,-1,-2))
 b=a[...,0:1]@np.swapaxes(a[...,0:1],-1,-2)/H[...,n:n+1,n:n+1]
 for name,sel in [('37–60',slice(4,12,2)),('37–46',slice(4,8,2)),('43–82',slice(6,14,2)),('47–60',slice(8,12,2)),('61–82',slice(12,14,2)),('delta z',slice(16,18,2)),('rim',slice(18,20,2)),('step high',slice(20,22,2)),('step 37–60',slice(22,24,2)),('grating 42 x',slice(24,26,2))]:
  c=np.zeros(n);c[sel]=1.
  base=c@g@c
  both=c@q@c
  gain=c@b@c
  vals=both.sum(1)/base.sum(1)
  print('%s %.2f%% both %.2f%% gain, folds %.1f–%.1f, BF %.1f%% DF %.1f%% DF share %.1f%%'%(name,100*both.sum()/base.sum(),100*gain.sum()/base.sum(),100*vals.min(),100*vals.max(),100*both[:,idx].sum()/base[:,idx].sum(),100*both[:,~idx].sum()/base[:,~idx].sum(),100*base[:,~idx].sum()/base.sum()))
