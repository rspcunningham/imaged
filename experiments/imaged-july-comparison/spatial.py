"""Outer flanks of the USAF chart. Distances are in reconstructed object pixels."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
R=Path(__file__).resolve().parent
T=R/'tables'
N=896
DX=1.12/(4*2.7)
UM_PER_FIELD=DX*N
STEP=[200,500,1000]
CONDITIONS=['SN','DS']
EDGES=[(484,544,225),(605,669,593),(243,290,588)]
EDGE_NAMES=['Square','8.1 Y','8.6 Y']
# Exclude numbers, the square, the spot, and incomplete group 7 bars.
# Coordinates come from visual chart layout, in x0,y0,x1,y1 order.
OBSTACLES=[(0,0,85,896),(780,0,896,896),(124,116,210,606),(286,0,380,112),
           (590,0,687,119),(460,131,563,227),(682,120,748,319),(690,462,757,606),
           (576,349,611,394)]
def intensity(k,arm,n):
    with np.load(R/'results'/f'fold{k}'/arm/f'{n:04}.npz') as f:
        z=f['object'].astype(complex)
    im=abs(z)**2
    return im/im[648:832,416:596].mean()
def bar_rois():
    rois={}
    for v in json.loads((R/'mtf_template.json').read_text())['bar_rois']:
        g,e,o=v['group'],v['element'],v['orientation']
        if g<8:continue
        t=v['rect']
        box=((t['x0']-400)*4,(t['y0']-248)*4,(t['x1']-400)*4,(t['y1']-248)*4)
        key=f'{g}.{e} {o}'
        pitch=1000./(DX*2**(g+(e-1)/6))
        rois[key]=dict(name=key,element=f'{g}.{e}',group=g,axis=o,pitch=pitch,box=box)
    assert len(rois)==18
    return rois
def order_box(box,axis):
    return box if axis=='X' else (box[1],box[0],box[3],box[2])
def strip(im,orient,lo,hi):
    return (im.T if orient=='X' else im)[:,lo:hi].mean(axis=1)
def geometry():
    # Estimate the central dark stripe by fitting one sinusoid within each template.
    # Keep its phase fixed when comparing steps, folds and fits.
    im=np.mean([intensity(k,'SN',500) for k in range(4)],axis=0)
    rois=bar_rois()
    rows=[]
    for key,roi in rois.items():
        axis,pitch=roi['axis'],roi['pitch']
        beg,l,end,h=order_box(roi['box'],axis)
        lo,hi=round(.75*l+.25*h),round(.25*l+.75*h)
        ref=(beg+end-1)/2
        p=strip(im,axis,lo,hi)
        x=np.arange(beg,end)-ref
        w=2*np.pi/pitch
        X=np.column_stack([np.ones_like(x),np.cos(w*x),np.sin(w*x)])
        c,a,b=np.linalg.lstsq(X,p[beg:end],rcond=None)[0]
        offset=float(np.arctan2(-b,-a)/w)
        contrast=np.hypot(a,b)
        center=ref+offset
        blocks=[v['box'] for k,v in rois.items() if k!=key]+OBSTACLES
        for side in [-1,1]:
            boundary=center+side*1.25*pitch
            gaps=[min(115,(N-1-boundary if side==1 else boundary))]
            for box in blocks:
                a1,l1,b1,h1=order_box(box,axis)
                if h1<=lo or l1>=hi:continue
                if side==1 and a1>=ref:gaps.append(a1-boundary)
                if side==-1 and b1<=ref:gaps.append(boundary-(b1-1))
            clear=int(np.floor(min(gaps)))
            rows.append(dict(name=key,element=roi['element'],axis=axis,pitch=pitch,width=pitch/2,side=side,
                       center=center,shift=offset,contrast=contrast,lo=lo,hi=hi,boundary=boundary,
                       clear=clear,flank=key+(' +' if side>0 else ' −')))
    return pd.DataFrame(rows)
def subpeak(y,j):
    den=y[j+1]+y[j-1]-2*y[j]
    return j+(0.5*(y[j-1]-y[j+1])/den if den!=0 else 0.)
def positions(x,y,sigma=1.5):
    # No search centered on a preferred period. Detect the first above-white peak
    # and the next prominent trough. Treat undetected half-cycles explicitly.
    yy=gaussian_filter1d(y,sigma) if sigma else y
    peaks=find_peaks(yy,prominence=.05)[0]
    dips=find_peaks(-yy,prominence=.03)[0]
    peaks=[j for j in peaks if x[j]>=0 and yy[j]>1.]
    out=dict(crest=np.nan,trough=np.nan,period=np.nan,peak_level=np.nan,dip_level=np.nan)
    if not peaks:return out
    j=peaks[0]
    xp=x[0]+subpeak(yy,j)
    out.update(crest=xp,peak_level=yy[j])
    later=[i for i in dips if i>j]
    if not later:return out
    i=later[0]
    if yy[i]>=1 or yy[j]-yy[i]<.08:return out
    xt=x[0]+subpeak(yy,i)
    out.update(trough=xt,dip_level=yy[i],period=2*(xt-xp))
    return out
def common(x,y,sigma=1.5):
    # More direct reading of the original figure, using its fixed windows.
    yy=gaussian_filter1d(y,sigma) if sigma else y
    a=np.where((x>=0)&(x<=13))[0]
    b=np.where((x>=12)&(x<=24))[0]
    j=a[yy[a].argmax()];k=b[yy[b].argmin()]
    crest=x[0]+subpeak(yy,j) if yy[j-1]<=yy[j]>=yy[j+1] else float(x[j])
    dip=x[0]+subpeak(yy,k) if yy[k-1]>=yy[k]<=yy[k+1] else float(x[k])
    return dict(crest=crest,trough=dip,period=2*(dip-crest),peak_level=yy[j],dip_level=yy[k])
def targets(geom,conditions=CONDITIONS):
    data=[];strips=[];original=[]
    for arm in conditions:
        for step in STEP:
            stack=np.stack([intensity(k,arm,step) for k in range(4)])
            for k,im in enumerate([*stack,stack.mean(axis=0)]):
                attrs=dict(arm=arm,step=step,fold=k if k<4 else -1)
                x=np.arange(-25,36)
                z=np.stack([im[y-25:y+36,a:b].mean(1) for a,b,y in EDGES])
                for tag,y in zip(EDGE_NAMES+['Mean'],[*z,z.mean(0)]):
                    for sigma in [0.,1.5]:
                        original.append(dict(**attrs,name=tag,sigma=sigma,**common(x,y,sigma)))
                for g in geom.itertuples():
                    if g.clear<28:continue
                    prof=strip(im,g.axis,g.lo,g.hi)
                    x=np.arange(-round(g.width),g.clear+1)
                    y=np.interp(g.boundary+g.side*x,np.arange(len(prof)),prof)
                    if k==4:
                        for j,v in zip(x,y):
                            strips.append(dict(**attrs,flank=g.flank,d=j,intensity=v))
                    for length in [28,36,44]:
                        if length>g.clear:continue
                        # Same usable range in each test. A longer open flank gets no extra search.
                        sel=x<=length
                        for sigma in [1.,1.5,2.5]:
                            data.append(dict(**attrs,flank=g.flank,element=g.element,axis=g.axis,pitch=g.pitch,
                                  length=length,sigma=sigma,**positions(x[sel],y[sel],sigma)))
    return pd.DataFrame(data),pd.DataFrame(strips),pd.DataFrame(original)
def compare(data):
    # Each USAF element gets equal weight, regardless of its clear sides.
    by=data.groupby(['element','pitch'],as_index=False).period.mean().dropna()
    if len(by)<3:return dict(n_el=len(by))
    x,y=by.pitch.to_numpy(),by.period.to_numpy()
    a=[];b=[]
    for i in range(len(x)):
        t=np.arange(len(x))!=i
        a.append(y[i]-y[t].mean())
        b.append(y[i]-x[i]*(x[t]@y[t])/(x[t]@x[t]))
    return dict(n_el=len(x),mean_period=y.mean(),median_period=np.median(y),
       const_rmse=np.mean(np.square(a))**.5,pitch_rmse=np.mean(np.square(b))**.5,
       correlation=np.corrcoef(x,y)[0,1],slope=np.polyfit(x,y,1)[0],
       min_pitch=x.min(),max_pitch=x.max())
def summary(data):
    keys=['arm','step','fold','length','sigma']
    rows=[]
    for tag,group in data.groupby(keys):
        v=group.period.dropna()
        rows.append(dict(**dict(zip(keys,tag)),eligible=len(group),detected=len(v),
            median_flank=v.median(),p25=v.quantile(.25),p75=v.quantile(.75),
            x_med=group.loc[group.axis=='X','period'].median(),y_med=group.loc[group.axis=='Y','period'].median(),
            **compare(group)))
    return pd.DataFrame(rows)
def main():
    g=geometry()
    g.to_csv(T/'flanks.csv',index=False)
    data,strips,orig=targets(g)
    data.to_csv(T/'periods.csv',index=False)
    strips.to_csv(T/'strips.csv',index=False)
    orig.to_csv(T/'three_edges.csv',index=False)
    s=summary(data)
    s.to_csv(T/'period_summary.csv',index=False)
    print(s[(s.fold==-1)&(s.length==36)&(s.sigma==1.5)].round(3).to_string(index=False))
    print(orig[(orig.fold==-1)&(orig.name=='Mean')].round(3).to_string(index=False))
if __name__=='__main__':main()
