"""Independent spatial scales in the clear field, fitted pupil and LED geometry."""
from pathlib import Path
import json
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy import fft
from scipy.signal import windows,find_peaks
from spatial import R,T,N,DX,UM_PER_FIELD,intensity
PATCH={'white':np.s_[648:832,416:596],'left':np.s_[648:832,134:314]}
FMAX=150
A=np.arange(-FMAX,FMAX+1)
Y,X=np.meshgrid(A,A,indexing='ij')
RAD=np.rint(np.hypot(X,Y)).astype(int)
SECTORS={'all':RAD<=FMAX,'X':(RAD<=FMAX)&(abs(Y)<=np.tan(np.pi/8)*abs(X)),
         'Y':(RAD<=FMAX)&(abs(X)<=np.tan(np.pi/8)*abs(Y))}
INDEX=np.arange(-FMAX,FMAX+1)%N
def estimate(im,w):
    a=im[w].copy()
    h,b=a.shape
    sx=np.arange(b)-(b-1)/2
    sy=np.arange(h)-(h-1)/2
    a-=a.mean()
    a-=sx*((a.mean(0)@sx)/(sx@sx))
    a-=sy[:,None]*((a.mean(1)@sy)/(sy@sy))
    taper=np.hanning(h)[:,None]*np.hanning(b)[None,:]
    # Divide by window energy, not by the zero-padded area.
    sp=fft.fft2(a*taper,s=(N,N))[np.ix_(INDEX,INDEX)]
    power=abs(sp)**2/(taper**2).sum()
    result={}
    for tag,mask in SECTORS.items():
        r=RAD[mask]
        counts=np.bincount(r,minlength=FMAX+1)
        band=np.bincount(r,weights=power[mask],minlength=FMAX+1)
        result[tag]=band/np.maximum(counts,1)
    return result,power
def patches():
    rows=[];maps={}
    for k in range(4):
        for arm in ['SN','DS']:
            base=intensity(k,arm,200)
            final=intensity(k,arm,1000)
            seq={'200':base,'500':intensity(k,arm,500),'1000':final,'change':final-base}
            if arm=='SN':seq['start']=intensity(k,arm,0)
            for step,im in seq.items():
                for patch,w in PATCH.items():
                    bands,p=estimate(im,w)
                    if patch=='white':
                        tag=arm+'_'+step
                        if tag not in maps:maps[tag]=p/4
                        else:maps[tag]+=p/4
                    for sector,power in bands.items():
                        for j,v in enumerate(power):
                            rows.append(dict(arm=arm,step=step,fold=k,patch=patch,axis=sector,
                                radius=j,lpmm=j*1000/UM_PER_FIELD,power=v))
    np.savez_compressed(T/'maps.npz',**{key:v.astype('f') for key,v in maps.items()})
    df=pd.DataFrame(rows)
    df.to_csv(T/'white_power.csv',index=False)
    return df
def peaks(df):
    keys=['arm','step','patch','axis']
    d=df.groupby(keys+['radius'],as_index=False).power.mean()
    groups=[(d,-1)]+[(p,k) for k,p in df.groupby('fold')]
    out=[]
    for table,k in groups:
        for attr,g in table.groupby(keys):
            power=g.sort_values('radius').power.values
            # Avoid broad field gradients slower than 2 cycles across the crop.
            # The upper bound is the camera Nyquist in object coordinates.
            i=np.argmax(power[10:113])+10
            j=i
            while j>10 and power[j-1]>=power[i]/2:j-=1
            h=i
            while h<112 and power[h+1]>=power[i]/2:h+=1
            other=find_peaks(power)[0]
            other=sorted([q for q in other if 10<=q<=112 and abs(q-i)>=5],key=lambda q:-power[q])
            r=other[0] if other else None
            out.append(dict(**dict(zip(keys,attr)),fold=k,frequency_bin=i,lpmm=i*1000/UM_PER_FIELD,
                            period=N/i,power=power[i],half_low=j,half_high=h,second_bin=r,
                            second_relative=power[r]/power[i] if r is not None else np.nan))
    f=pd.DataFrame(out)
    f.to_csv(T/'white_peaks.csv',index=False)
    return f
def optics():
    basic=[];cover=[]
    ring=np.arange(7)
    freq=np.arange(0,125,.25)
    for k in range(4):
        path=R/'inputs'/f'fold{k}'
        m=json.loads((path/'meta.json').read_text())
        x,y=np.load(path/'kxy.npy')[:,:97]*224.
        radius=np.hypot(x,y)
        labels=np.array([int(v[4:6]) for v in m['fit']])
        for arm in ['SN','DS']:
            for step in [200,500,1000]:
                with np.load(R/'results'/f'fold{k}'/arm/f'{step:04}.npz') as d:
                    p=float(d['cutoff'].item())*N
                info=dict(fold=k,arm=arm,step=step)
                br=radius<p
                assert np.array_equal(br,labels<=2)
                stats={'Pupil radius':p,'Twice pupil radius':2*p,'Inner support limit':p+radius[br].max(),
                       'Outer support limit':p+radius.max(),'Camera Nyquist':112.,'Object Nyquist':448.,
                       'Nominal pupil radius':UM_PER_FIELD*.15/.525}
                for r in [1,2,4,5,6]:
                    shift=radius[labels==r].mean()
                    stats[f'Ring {r} shift']=shift
                    stats[f'Ring {r} low']=max(0,shift-p)
                    stats[f'Ring {r} high']=shift+p
                for name,value in stats.items():
                    basic.append(dict(**info,name=name,cycles_per_field=value,period=N/value if value else np.nan,
                                lpmm=value*1000/UM_PER_FIELD))
                # Circular-pupil surrogate. Fraction of angles on a radius f inside a disk.
                f=freq[:,None]
                d=radius[None,:]
                cos=(f*f+d*d-p*p)/(2*np.maximum(f*d,1e-12))
                hit=np.arccos(np.clip(cos,-1.,1.))/np.pi
                bright=hit[:,br].sum(1)
                dark=hit[:,~br].sum(1)
                for q,u,v in zip(freq,bright,dark):
                    cover.append(dict(**info,radius=q,inner=u,outer=v,total=u+v))
    df=pd.DataFrame(basic)
    df.to_csv(T/'optics.csv',index=False)
    pd.DataFrame(cover).to_csv(T/'coverage.csv',index=False)
    return df
def flank_power():
    d=pd.read_csv(T/'strips.csv')
    g=pd.read_csv(T/'flanks.csv')
    rows=[]
    for (arm,step,flank),s in d.groupby(['arm','step','flank']):
        if g.loc[g.flank==flank,'clear'].iat[0]<76:continue
        y=s.query('d>=2 and d<=76').intensity.to_numpy()
        x=np.arange(len(y))
        w=windows.tukey(len(y),.25)
        a=y-np.polyval(np.polyfit(x,y,1),x)
        p=abs(fft.rfft(a*w,n=N))**2/(w@w)
        for j,v in enumerate(p[:151]):
            rows.append(dict(arm=arm,step=step,flank=flank,radius=j,power=v))
    pd.DataFrame(rows).to_csv(T/'flank_power.csv',index=False)
def main():
    p=peaks(patches())
    print(p[(p.fold==-1)&(p.axis=='all')].round(3).to_string(index=False))
    f=optics()
    print(f[(f.arm=='SN')&(f.step==1000)].groupby('name')[['cycles_per_field','period','lpmm']].mean().round(2))
    flank_power()
if __name__=='__main__':main()
