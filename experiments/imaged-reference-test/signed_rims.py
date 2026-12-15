"""Do the coordinated directions from the sensitivity study actually brighten each edge?"""
from pathlib import Path
import numpy as np,pandas as pd,sys
from scipy.fft import fft2,ifft2
R=Path(__file__).resolve().parent
J=R.parent/'imaged-july-comparison'
sys.path.insert(0,str(J))
from assess import profile,W,EDGES
f=np.fft.fftfreq(896)*896
rad=np.rint(np.hypot(f[:,None],f[None,:]))
bands=[(0,25),(26,36),(37,46),(47,60),(37,60),(61,82),(43,82),(83,700)]
def intensities(z):
    t=abs(z)**2
    return t/t[W].mean()
def score(image):
    return np.stack([image[y:y+25,x0:x1].mean(1) for x0,x1,y in EDGES])
def run():
    rows=[]
    for k in range(4):
        def read(n):
            return np.load(J/'results'/f'fold{k}'/'SN'/f'{n:04}.npz')['object'].astype(complex)
        final=read(1000);initial=read(200)
        aux=initial*np.vdot(initial,final)/np.vdot(initial,initial)
        delta=fft2(final-aux)
        for step,z in [(200,initial),(1000,final)]:
            ft=fft2(z)
            s=score(intensities(z))
            peaks=s[:,:14].argmax(1)
            dips=12+s[:,12:].argmin(1)
            idx=np.arange(3)
            for lo,hi in bands:
                B=(rad>=lo)&(rad<=hi)
                H=ifft2(ft*B)
                change=ifft2(delta*B)
                for name,h in [('scale',H),('rotate',1j*H),('motion',change)]:
                    if name=='motion' and step!=1000:continue
                    deriv=2*(z.conj()*h).real
                    d=score((deriv-intensities(z)*deriv[W].mean())/(abs(z[W])**2).mean())
                    up=score(intensities(z+.1*h))
                    down=score(intensities(z-.1*h))
                    for i in idx:
                        row=dict(fold=k,step=step,strip=i,band=f'{lo}-{hi}',direction=name,
                             peak_at=peaks[i],trough_at=dips[i],peak=s[i,peaks[i]]-1,
                             slope=d[i,peaks[i]],dip_slope=d[i,dips[i]],contrast_slope=d[i,peaks[i]]-d[i,dips[i]],
                             peak_up=up[i,:14].max()-s[i,peaks[i]],peak_down=down[i,:14].max()-s[i,peaks[i]])
                        rows.append(row)
    t=pd.DataFrame(rows)
    t.to_csv(R/'tables'/'signed_rims.csv',index=False)
    print(t.query("step==1000 and direction=='scale'").groupby('band')[['slope','dip_slope','contrast_slope','peak_up','peak_down']].mean().round(4))
    print(t.query("band=='37-60'").groupby(['step','direction']).agg(
        positive=('slope',lambda v:sum(v>0)),slope=('slope','mean'), min_slope=('slope','min'), max_slope=('slope','max'),
        contrast=('contrast_slope','mean'),up=('peak_up','mean'),down=('peak_down','mean')).round(5).to_string())
    print(t.query("step==1000 and direction=='scale' and band=='37-60'").round(4).to_string(index=False))
if __name__=='__main__':run()
