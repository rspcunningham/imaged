"""Frequency controls from the previous gain intervention and actual measured pixels."""
import numpy as np
import pandas as pd
import json
from scipy.fft import fft2
from spatial import R,T,N,intensity
from spectrum import estimate,PATCH
from attribution import radial,masks
def image(f):
    im=abs(f['object'].astype(complex))**2
    return im/im[PATCH['white']].mean()
def gain():
    folder=R/'inputs'/'gain_control'
    start,other,lock,release=[np.load(folder/(x+'.npz')) for x in
                            ['locked_400','release_400','locked_500','release_500']]
    for key in ['object','gains','offsets','pupil','cutoff']:
        assert np.array_equal(start[key],other[key])
    assert np.array_equal(start['gains'][16:],lock['gains'][16:])
    assert not np.array_equal(start['gains'][16:],release['gains'][16:])
    a,b,c=map(image,[start,lock,release])
    mask=masks(a)
    out=[];power=[]
    for name,z in [('locked',b-a),('release',c-a),('difference',c-b),
                   ('late_original',intensity(0,'SN',1000)-intensity(0,'SN',200))]:
        for label,m in mask.items():
            mean=m.mean(axis=0)
            spectrum=radial(fft2(z)*fft2(mean).conj())
            assert np.isclose(spectrum.sum(),(z*mean).sum())
            for r,v in enumerate(spectrum):
                out.append(dict(branch=name,metric=label,radius=r,change=v))
        for patch,window in PATCH.items():
            ps,_=estimate(z,window)
            for r,v in enumerate(ps['all']):
                power.append(dict(branch=name,patch=patch,radius=r,power=v))
    d=pd.DataFrame(out)
    d.to_csv(T/'gain_contributions.csv',index=False)
    p=pd.DataFrame(power)
    p.to_csv(T/'gain_power.csv',index=False)
    print('Blank patch difference modes')
    q=p[p.radius.between(10,112)]
    print(q.loc[q.groupby(['branch','patch']).power.idxmax()].round(6))
    for (tag,name),g in d.groupby(['metric','branch']):
        total=g.change.sum()
        bits=[g[g.radius.between(i,j)].change.sum() for i,j in [(0,25),(26,36),(37,46),(47,60),(61,82),(83,700)]]
        print(tag,name,'total %.4f'%total,'37–60 %.2f%%'%(100*sum(bits[2:4])/total),np.round(bits,4))
def raw():
    path=R/'inputs'/'fold0'
    m=json.loads((path/'meta.json').read_text())
    obs=np.load(path/'observed.npy',mmap_mode='r')
    rows=[]
    # Camera samples are spaced four object pixels apart. Use the common field
    # length by zero padding each sensor patch to 224, never by upsampling it.
    from spectrum import fft
    side=224
    axis=fft.fftfreq(side)*side
    rings=np.rint(np.hypot(axis[:,None],axis[None,:])).astype(int)
    for name,roi in PATCH.items():
        sy,sx=roi
        for label,o in zip(m['fit']+m['withhold'],obs):
            a=o[sy.start//4:sy.stop//4,sx.start//4:sx.stop//4].astype(float)
            h,w=a.shape
            x=np.arange(w)-(w-1)/2
            y=np.arange(h)-(h-1)/2
            a-=a.mean()
            a-=x*((a.mean(0)@x)/(x@x))
            a-=y[:,None]*((a.mean(1)@y)/(y@y))
            taper=np.hanning(h)[:,None]*np.hanning(w)[None,:]
            p=abs(fft.fft2(a*taper,s=(side,side)))**2/(taper*taper).sum()
            v=np.bincount(rings.ravel(),weights=p.ravel())/np.maximum(1,np.bincount(rings.ravel()))
            for r,value in enumerate(v[:113]):
                rows.append(dict(filename=label,ring=int(label[4:6]),patch=name,radius=r,power=value,
                         relative=value/v[10:113].max()))
    df=pd.DataFrame(rows)
    df.to_csv(T/'raw_power.csv.gz',index=False)
    q=df[df.radius.between(10,112)].groupby(['patch','ring','radius'],as_index=False).relative.median()
    for (name,ring),g in q.groupby(['patch','ring']):
        print(name,ring,'raw mode',int(g.loc[g.relative.idxmax(),'radius']),'peak 37–46',round(g.loc[g.radius.between(37,46),'relative'].max(),3))
if __name__=='__main__':gain();raw()
