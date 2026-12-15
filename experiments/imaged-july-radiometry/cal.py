"""Radiometry from 15 coarse USAF triplets disjoint from the reconstruction area."""
from geometry import *
import pandas as pd
from scipy.special import expit
import sys
I=D/'inputs'
T=D/'tables'
# Locations in 2x2 raw Bayer tiles (mean of green subpixels). Training uses x=[200,312), y=[124,236).
centers=[(6,2,195,135,75),(6,3,187,134,132),(6,4,179,132,182),
         (6,5,172,131,227),(6,6,165,129,267),(5,3,441,534,104),
         (5,4,454,538,194),(5,5,466,540,274)]
def layout():
    a=[]
    for g,e,c,d,y in centers:
        p=1000*2.7/(1.12*2**(g+(e-1)/6))
        for axis,x in [('X',c),('Y',d)]:
            if g==6 and e==3 and axis=='X':continue  # box crosses the fit crop
            a.append(dict(group=g,element=e,axis=axis,x=x,y=y,pitch=p,feature=f'{g}.{e} {axis}'))
    return pd.DataFrame(a)
def extract(src):
    source=Path(src)
    infoj=json.loads((source/'info.json').read_text())
    assert infoj['bayer_format']=='BGGR'
    pics={v['filename']:v for v in infoj['captures'] if int(v['filename'].split('-')[1][:2])!=3}
    def read(n):
        frame=np.load(source/'captures'/n).astype(float)
        return (frame[1::2,::2]+frame[::2,1::2])/2
    darks={}
    for label,v in pics.items():
        if not v['led_positions']:darks.setdefault(v['exposure'],[]).append(read(label))
    darks={t:np.mean(darks[t],axis=0) for t in darks}
    ref=layout()
    ref.to_csv(I/'targets.csv',index=False)
    a=[]
    for fname,v in pics.items():
        if not v['led_positions']:continue
        r=int(fname[4:6]);t=v['exposure']
        z=(read(fname)-darks[t])/t
        loc=v['led_positions'][0]
        dx,dy,dz=[loc[n] for n in ['x','y','z']]
        factor=(1.12/2.7/.525)/np.linalg.norm([dx,dy,dz])
        # Local averages in broad clear and opaque regions, far from any transition.
        def region(x,y,h,w):
            assert x+w<=200 or x>=312 or y+h<=124 or y>=236
            return z[y:y+h,x:x+w].mean()
        blk=np.mean([region(x,463,104,14) for x in [124,200,275]]+[region(409,y,14,130) for y in [443,519]])
        whl=region(28,80,237,43)
        whr=region(360,99,199,39)
        white=np.mean([region(x,465,104,12) for x in [163,238]]+[region(410,y,12,131) for y in [481,557]])
        for f in ref.itertuples():
            for pad in [0,.16,.28]:
                a0=int(np.round((1.25+pad)*f.pitch/2))
                area=(4*a0)**2
                raw=region(f.x-a0,f.y-a0,2*a0,2*a0)
                a.append(dict(fname=fname,ring=r,exposure=t,kx=dx*factor,ky=dy*factor,
                        feature=f.feature,group=f.group,axis=f.axis,pitch=f.pitch,area=area,pad=pad,
                        raw=raw,black=blk,clear=white,left=whl,right=whr))
    df=pd.DataFrame(a)
    assert df.fname.nunique()==129
    df.to_csv(I/'measurements.csv',index=False)
    return df
def expected(df,na=.15,duty=.5):
    # Integrated power of isolated continuous triplet via Parseval, integrating in shifted pupil coordinates.
    # 192 by 192 midpoint quadrature over the pupil's bounding square.
    leds=df[['fname','kx','ky','ring']].drop_duplicates()
    features=layout()
    out=[]
    n=192
    fc=na*1.12/2.7/.525
    q=(np.arange(n)+.5-n/2)*2*fc/n
    ky,kx=np.meshgrid(q,q,indexing='ij')
    aperture=(kx*kx+ky*ky<fc**2).astype(float)*(2*fc/n)**2
    for f in features.itertuples():
        p=f.pitch
        A=(leds.kx if f.axis=='X' else leds.ky).values[:,None]+q
        B=(leds.ky if f.axis=='X' else leds.kx).values[:,None]+q
        v=(duty*p*np.sinc(duty*p*A)*(1+2*np.cos(2*np.pi*p*A)))**2
        h=(2.5*p*np.sinc(2.5*p*B))**2
        e=((v@aperture)*h).sum(1)
        out.extend(dict(fname=s,feature=f.feature,energy=w) for s,w in zip(leds.fname,e))
    return pd.DataFrame(out)
def estimate(df,subset=0,pad=.16,na=.15,duty=.5,bg='mix',exp=None):
    d=df[df['pad'].eq(pad)].copy()
    if subset:d=d[d.group==subset]
    # Subtract baseline weighted by the area of nominal clear and opaque regions.
    f=3*2.5*duty*d.pitch**2/d.area
    white=np.where(d.group==5,d.right,d.left)
    background={'mix':(1-f)*white+f*d.black,'clear':white,'black':d.black,'none':0,'remote':(1-f)*d.clear+f*d.black}[bg]
    d['signal']=(d.raw-background)*d.area
    if exp is None:exp=expected(d,na,duty)
    d=d.merge(exp,on=['fname','feature'])
    g=d.groupby(['fname','ring']).agg(signal=('signal','sum'),energy=('energy','sum'),w=('clear','mean'),l=('left','mean'),r=('right','mean'),b=('black','mean')).reset_index()
    g['estimate']=np.where(g.ring<3,(g.w+g.l+g.r)/3-g.b,g.signal/g.energy)
    r={}
    for k in range(4):
        names=info(k)[0][:97]
        tr=g[g.fname.isin(names)]
        assert len(tr)==97
        den=tr[tr.ring<3].estimate.median()
        r[k]={j:tr[tr.ring==j].estimate.median()/den for j in (4,5,6)}
    g['relative']=g.estimate/g[g.ring<3].estimate.median()
    return g,r
def main():
    df=extract(sys.argv[1]) if len(sys.argv)>1 else pd.read_csv(I/'measurements.csv')
    pred=expected(df)
    pred.to_csv(I/'predictions.csv',index=False)
    g,r=estimate(df,exp=pred)
    print(g.groupby('ring').relative.describe().round(3).to_string())
    print(r)
    g.to_csv(T/'led_calibration.csv',index=False)
    (I/'coarse.json').write_text(json.dumps(r,indent=2))
    rows=[]
    for key,settings in [('primary',{}),('group5',dict(subset=5)),('group6',dict(subset=6)),('tighter',dict(pad=0)),('wider',dict(pad=.28)),
                 ('NA145',dict(na=.145)),('NA155',dict(na=.155)),('duty45',dict(duty=.45)),('duty55',dict(duty=.55)),
                 ('black',dict(bg='black')),('white',dict(bg='clear')),('remote',dict(bg='remote')),('zero',dict(bg='none'))]:
        t,u=estimate(df,exp=pred if not ('na' in settings or 'duty' in settings) else None,**settings)
        for k,a in u.items():rows.append(dict(variant=key,fold=k,**{f'ring{j}':a[j] for j in a}))
    s=pd.DataFrame(rows)
    print(s.groupby('variant').mean().round(3).to_string())
    s.to_csv(T/'sensitivity.csv',index=False)
if __name__=='__main__':main()
