"""A scoring sensitivity check. Estimate one displacement from coarse content outside group 9."""
from metrics import *
from scipy.optimize import minimize
from scipy.signal.windows import tukey
from scipy.ndimage import gaussian_filter
bf=np.load(D/'evaldata'/'bright.npy')
# Downsample the field with the sensor convention. No group 9 texture can set the offset.
y,x=np.indices((224,224))
window=tukey(224,.35)
taper=window[None]*window[:,None]
mask=(x>127)&(x<190)&(y>17)&(y<95)
taper[mask]=0.
taper*=1-gaussian_filter(mask.astype(float),sigma=5)
def ft(a):
    return fft2(taper*(a-(taper*a).sum()/taper.sum()))
fy,fx=np.meshgrid(np.fft.fftfreq(224)*224,np.fft.fftfreq(224)*224,indexing='ij')
def displacement(im,b,hi):
    use=(np.hypot(fx,fy)>=3)&(np.hypot(fx,fy)<hi)
    a=ft(im)[use]*ft(b)[use].conj()
    k=2j*np.pi/896*np.stack([fx[use],fy[use]],axis=1)
    a/=abs(a).sum()
    def score(v):
        m=a*np.exp(k@v)
        return -m.real.sum(),-(m@k).real
    return minimize(score,[0.,0.],jac=True,method='L-BFGS-B',bounds=[(-10,10),(-10,10)],options=dict(gtol=1.e-11)).x
def compute():
    assert np.allclose(displacement(np.roll(bf,(1,-1),axis=(0,1)),bf,22),[-4,4],atol=.5)
    out=[]
    for p in sorted((D/'fits').glob('fold*/*/[012]*.metrics')):
        sc=json.loads(p.read_text())['summary']
        init={k:sc[k] for k in ['fold','arm','step']}
        im=intensity(np.load(p.with_suffix('.npz'))['object'])
        low=im.reshape(224,4,224,4).mean((1,3))
        for hi in [16,22]:
            dx,dy=displacement(low,bf,hi)
            for ref,frame in LAYOUTS.items():
                for b in frame.itertuples():
                    if b.name.startswith('9'):
                        v=bar_metrics(im,b._replace(x=b.x+dx,y=b.y+dy))
                        out.append(dict(**init,dx=dx,dy=dy,hi=hi,registration=ref,**v))
    d=pd.DataFrame(out)
    d.to_csv(T/'position.csv',index=False)
    summary=[]
    for (arm,step,ref,hi),z in d.groupby(['arm','step','registration','hi']):
        fine=z[z.feature.str.startswith('9.3')]
        summary.append(dict(arm=arm,step=step,ref=ref,hi=hi,dx=z.dx.mean(),dy=z.dy.mean(),
            gaps=z.gaps.sum(),fine_gaps=fine.gaps.sum(),corr=z['corr'].mean(),fine_corr=fine['corr'].mean()))
    t=pd.DataFrame(summary)
    t.to_csv(T/'position_means.csv',index=False)
    print(t.query('ref=="bf" and hi==22 and step==1000').round(4).to_string(index=False))
if __name__=='__main__':compute()
