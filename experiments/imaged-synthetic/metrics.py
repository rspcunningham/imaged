"""Profile, object and frequency diagnostics independent of optimizer."""
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates
from scipy.fft import fft2,ifft2
from target import *
import sys
A,P,M=build()
TRUE=A.astype(float)*np.exp(1j*P.astype(float))
W=WHITE
T=(A.astype(float)/W)**2
OK=A>W*.1
X0,Y0,X1,Y1=WHITE_PATCH
DELTA=np.arange(-14,32)
EDGES={}
for box in M['squares']:
    for face in range(4):
        theta=np.deg2rad(box['angle']+90*face)
        c,s=np.cos(theta),np.sin(theta)
        v=np.arange(-22,23)[None,:]
        u=(DELTA+36)[:,None]
        xy=box['cy']+s*u+c*v,box['cx']+c*u-s*v
        EDGES[box['id'],box['kind'],face]=(np.round(xy).astype(int) if not box['angle'] else np.array(xy))
def edge_curve(im,xy):
    return (im[tuple(xy)] if xy.dtype.kind=='i' else map_coordinates(im,xy,order=1)).mean(axis=1)
TRUES={e:edge_curve(T,xy) for e,xy in EDGES.items()}
def crossing(y,t):
    hits=np.flatnonzero((y[:-1]<t)&(y[1:]>=t))
    if not len(hits):return np.nan
    i=hits[np.argmin(abs(DELTA[hits]+1))]
    return DELTA[i]+.5+(t-y[i])/(y[i+1]-y[i])
def rms(z):return np.sqrt(np.mean(abs(z)**2))
def diagnostics(z,arm,step,trace,edges,bars):
    z=z.astype(complex)
    raw=abs(z)**2
    white=raw[Y0:Y1,X0:X1]
    img=raw/white.mean()
    scale=np.vdot(z,TRUE)/np.vdot(z,z).real
    ph=np.angle(z[OK]*scale*TRUE[OK].conj())
    key=dict(arm=arm,step=step)
    row=dict(**key,white=white.mean(),white_cv=white.std()/white.mean(),
           intensity_rmse=rms(img-T),amplitude_rmse=rms(abs(z)/np.sqrt(white.mean())-A/W),
           complex_rel=rms(z*scale-TRUE)/rms(TRUE),phase_rmse=rms(ph))
    for kind in ('plain','planted','slant','phase','mixed'):
        bunch=[]
        for e,xy in EDGES.items():
            if e[1]!=kind:continue
            y=edge_curve(img,xy)
            v=y[14:28]
            stat=dict(**key,kind=kind,box=e[0],face=e[2],peak=v.max()-1,peak_at=v.argmax(),trough=1-y[26:39].min(),
                    shift=crossing(y,.5),width=crossing(y,.9)-crossing(y,.1),
                    mae=np.mean(abs(y-TRUES[e])),profile_rmse=rms(y-TRUES[e]))
            edges.append(stat)
            bunch.append((y,stat))
        curve=np.mean([t[0] for t in bunch],axis=0)
        for k in ['peak','trough','mae','width','shift','profile_rmse']:
            vals=np.array([t[1][k] for t in bunch])
            row[k+'_'+kind]=np.mean(vals[np.isfinite(vals)]) if np.isfinite(vals).any() else np.nan
        for u,t in zip(DELTA,curve):trace.append(dict(**key,kind=kind,delta=u,intensity=t))
    row['excess_planted']=row['peak_planted']-row['peak_plain']
    for group in (8,9):
        stats=[]
        for b in M['bars']:
            if b['group']!=group:continue
            x,y,p=b['cx'],b['cy'],b['pitch']
            h=int(1.5*p)
            roi=np.s_[y-h:y+h+1,x-h:x+h+1]
            t=np.arange(-h,h+1)*2*np.pi/p
            basis=np.linalg.pinv(np.column_stack((np.ones_like(t),np.cos(t),np.sin(t))))
            def response(a):
                r=a[roi] if b['axis']=='X' else a[roi].T
                m=int(p)
                return (basis@r[h-m:h+m+1].mean(axis=0))[1:]
            t1,t2=response(T),response(img)
            stat=dict(**key,**b,rmse=rms(img[roi]-T[roi]),projection=(t1@t2)/(t1@t1),
                      angle_error=np.angle(complex(*t2)/complex(*t1)))
            stats.append(stat);bars.append(stat)
        for name in ['rmse','projection']:
            row[f'g{group}_'+name]=np.mean([t[name] for t in stats])
    return row
def baselines():
    f=np.fft.fftfreq(G)
    cutoff=.15/.525*DX
    radius2=np.full((G,G),np.inf)
    for kx,ky in np.load(HERE/'kxy.npy').T[:97]/R:
        radius2=np.minimum(radius2,(f[None,:]+kx)**2+(f[:,None]+ky)**2)
    dist=np.sqrt(radius2)/cutoff
    hard=dist<=1.
    taper=np.cos(np.clip((dist-.5)/.5,0,1)*np.pi/2)**2
    return {'truth':TRUE,'hard':ifft2(fft2(TRUE)*hard),'taper':ifft2(fft2(TRUE)*taper)}
def main():
    allrows=[];trace=[];edges=[];bars=[]
    cal=np.load(HERE/'measurement.npz')
    rings=np.array([int(n[4:6]) for n in json.loads((HERE/'split.json').read_text())['fit']])
    for arm,z in baselines().items():
        allrows.append(diagnostics(z,arm,-1,trace,edges,bars))
    for path in sorted((HERE/'fits').glob('*/[0-9]*.npz')):
        step=int(path.stem)
        if '--quick' in sys.argv and step not in (100,200,500,750,1000):continue
        with np.load(path) as d:
            row=diagnostics(d['object'],path.parent.name,step,trace,edges,bars)
            g=d['gains'].ravel().astype(float)
            off=d['offsets'].ravel().astype(float)
            row.update(train=d['train'].item(),held_true=d['held'].mean(),inner=g[rings<3].mean(),
                       gain_rmse=rms(g-1),offset_rmse=rms(off-cal['offsets'][:97]),na=d['cutoff'].item()*.525/DX,
                       pupil_rel=rms(d['pupil']-cal['pupil'])/rms(cal['pupil']))
            for r in np.unique(rings):
                row[f'ratio{r}']=g[rings==r].mean()/row['inner']
                row[f'bg{r}']=off[rings==r].mean()
        allrows.append(row)
    df=pd.DataFrame(allrows)
    for k,v in dict(summary=allrows,profiles=trace,edges=edges,bars=bars).items():
        pd.DataFrame(v).to_csv(HERE/'tables'/(k+'.csv'),index=False)
    print(df[df.step.isin([-1,200,500,1000])]['arm step peak_plain peak_planted excess_planted trough_plain width_plain peak_slant intensity_rmse g9_rmse g9_projection ratio6 train held_true'.split()].round(6).to_string(index=False))
if __name__=='__main__':main()
